"""Unified NFE=1 pre-head readout, multi-call Euler, and quartile depth hook engine."""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import torch

from .registry import ModelConfigContract


class PrefixComplete(Exception):
    """Raised cleanly after recording the target native solver call (default call 1)."""


class StopList(list):
    """Recorder list that triggers PrefixComplete once `stop` solver calls have completed."""

    def __init__(self, stop: int) -> None:
        super().__init__()
        self.stop = int(stop)

    def append(self, value: Any) -> None:
        super().append(value)
        if len(self) >= self.stop:
            raise PrefixComplete()


@dataclass
class CalibrationReceipt:
    """Summary comparing hooked and unhooked native action outputs."""

    model_id: int
    benchmark: str
    board: str | None
    native_output_exact: bool
    first_call_exact: bool
    max_abs_diff: float


def resolve_dotted_module(root: torch.nn.Module, dotted_path: str) -> torch.nn.Module:
    """Resolve a dotted attribute path on a PyTorch module."""
    current: Any = root
    for token in dotted_path.split("."):
        current = current[int(token)] if token.isdigit() else getattr(current, token)
    if not isinstance(current, torch.nn.Module):
        raise TypeError(f"Resolved attribute {dotted_path!r} is not an nn.Module: {type(current)}")
    return current


def slice_first4_positions(
    tensor: torch.Tensor,
    horizon: int,
    time_indices: tuple[int, ...] = (0, 1, 2, 3),
) -> torch.Tensor:
    """Select the first 4 valid action-horizon tokens from [B, L, D] -> [B, 4, D]."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D hidden tensor [B, L, D], got {tuple(tensor.shape)}.")
    action_tail = tensor[:, -horizon:, :]
    idx = torch.tensor(list(time_indices[:4]), device=action_tail.device, dtype=torch.long)
    return action_tail.index_select(dim=1, index=idx)


def slice_q_scored_view(
    noise: torch.Tensor,
    contract: ModelConfigContract,
) -> torch.Tensor:
    """Extract the scored initial-noise view [4, scored_channels] from native Q [..., T, C]."""
    if noise.ndim == 3:
        noise = noise[0]
    t_idx = torch.tensor(list(contract.action_q_time_indices[:4]), device=noise.device, dtype=torch.long)
    c_idx = torch.tensor(list(contract.effective_channels), device=noise.device, dtype=torch.long)
    return noise.index_select(dim=0, index=t_idx).index_select(dim=1, index=c_idx)


class ActionHeadHookRunner:
    """Read-only native action-head hook runner supporting NFE=1, multi-call, and depth taps.

    Records:
      - `H`: pre-projection input to the registered action output head (first 4 valid action tokens).
      - `Q`: native initial noise draw reused across panel observations.
      - Optional `depth`: quartile action-block outputs (25%, 50%, 75%, 100%) for Fig. 6(c,d) / Table S16.
      - Optional `Y` / `U_clean`: native head output & first-call clean estimate for Fig. 6(e) / Table S17.
    """

    def __init__(
        self,
        policy: torch.nn.Module,
        contract: ModelConfigContract,
        *,
        action_blocks: torch.nn.ModuleList | None = None,
        enable_depth_taps: bool = False,
    ) -> None:
        self.policy = policy
        self.contract = contract
        self.head_module = resolve_dotted_module(policy, contract.readout_module)
        self.action_blocks = action_blocks
        self.enable_depth_taps = enable_depth_taps
        self.calls: list[dict[str, torch.Tensor]] = []
        self.depth_records: dict[str, list[torch.Tensor]] = {}

    @contextmanager
    def capture(self, *, stop_after_call: int | None = 1) -> Iterator["ActionHeadHookRunner"]:
        """Attach read-only pre/post hooks to capture H (and optional depth/prediction tensors)."""
        self.calls = StopList(stop_after_call) if stop_after_call is not None else []
        self.depth_records = {}
        handles: list[Any] = []
        live: dict[str, torch.Tensor] = {}

        def _pre_head(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
            h_in = args[0]
            if self.contract.readout_position == "input" and isinstance(h_in, torch.Tensor):
                live["H_full"] = h_in.detach().float().clone()
                live["H"] = slice_first4_positions(
                    h_in, self.contract.noise_horizon, self.contract.action_q_time_indices
                ).detach().float().clone()

        def _post_head(_mod: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            y_out = output[0] if isinstance(output, (tuple, list)) else output
            if self.contract.readout_position == "output":
                live["H_full"] = y_out.detach().float().clone()
                live["H"] = slice_first4_positions(
                    y_out, self.contract.noise_horizon, self.contract.action_q_time_indices
                ).detach().float().clone()
            record = {
                "call_index": torch.tensor(len(self.calls) + 1),
                "H": live["H"],
                "H_full": live["H_full"],
            }
            if isinstance(y_out, torch.Tensor):
                record["Y"] = y_out.detach().float().clone()
            self.calls.append(record)

        handles.append(self.head_module.register_forward_pre_hook(_pre_head))
        handles.append(self.head_module.register_forward_hook(_post_head))

        if self.enable_depth_taps and self.action_blocks is not None and len(self.action_blocks) > 1:
            n_layers = len(self.action_blocks)
            tap_indices = sorted({max(0, math.ceil(n_layers * frac) - 1) for frac in (0.25, 0.50, 0.75, 1.00)})
            for layer_idx in tap_indices:
                tap_name = f"action_block_{layer_idx + 1:03d}"

                def _make_depth_hook(key: str):
                    def _hook(_mod: torch.nn.Module, _args: tuple[Any, ...], out: Any) -> None:
                        val = out[0] if isinstance(out, (tuple, list)) else out
                        if isinstance(val, torch.Tensor) and val.ndim == 3:
                            sliced = slice_first4_positions(
                                val, self.contract.noise_horizon, self.contract.action_q_time_indices
                            )
                            self.depth_records.setdefault(key, []).append(sliced.detach().float().clone())

                    return _hook

                handles.append(self.action_blocks[layer_idx].register_forward_hook(_make_depth_hook(tap_name)))

        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()

    def run_single(
        self,
        forward_fn: Callable[[], Any],
        *,
        stop_after_call: int | None = 1,
    ) -> dict[str, Any]:
        """Run one observation-noise query with optional prefix truncation after `stop_after_call`."""
        started = time.monotonic()
        truncated = False
        output = None
        try:
            with torch.no_grad(), self.capture(stop_after_call=stop_after_call):
                output = forward_fn()
        except PrefixComplete:
            truncated = True
        if not self.calls:
            raise RuntimeError(f"Action head {self.contract.readout_module!r} was never invoked.")
        return {
            "calls": list(self.calls),
            "H_first": self.calls[0]["H"],
            "Y_first": self.calls[0].get("Y"),
            "depth": {k: list(v) for k, v in self.depth_records.items()},
            "output": output,
            "truncated": truncated,
            "seconds": time.monotonic() - started,
        }

    def calibrate(
        self,
        forward_fn: Callable[[], torch.Tensor],
        reset_seed_fn: Callable[[], None],
    ) -> CalibrationReceipt:
        """Confirm hooked full run matches unhooked native output and NFE=1 matches call 1."""
        reset_seed_fn()
        with torch.no_grad():
            plain_out = forward_fn().detach().clone()

        reset_seed_fn()
        full_rec = self.run_single(forward_fn, stop_after_call=None)
        full_out = full_rec["output"].detach().clone()

        reset_seed_fn()
        fast_rec = self.run_single(forward_fn, stop_after_call=1)

        max_diff = float((plain_out.float() - full_out.float()).abs().max().item())
        return CalibrationReceipt(
            model_id=self.contract.model_id,
            benchmark=self.contract.benchmark,
            board=self.contract.board,
            native_output_exact=bool(torch.equal(plain_out, full_out)),
            first_call_exact=bool(torch.equal(full_rec["H_first"], fast_rec["H_first"])),
            max_abs_diff=max_diff,
        )

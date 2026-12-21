"""Diffusion Transformer family adapters: RDT-1B (ID 22) and H-RDT (ID 24) with FSDP-safe NFE=1 exit."""
from __future__ import annotations

import time
from typing import Any, Callable

import torch

from alignment.controls import GaussianOverride

from .hook_runner import resolve_dotted_module, slice_first4_positions, slice_q_scored_view
from .registry import ModelConfigContract


class FirstEvaluationReady(Exception):
    """Caught inside the FSDP root dispatch so FSDP parameter views restore cleanly."""


class DiffusionRDTAdapter:
    """Unified simulation adapter for Diffusion Transformer VLA policies (ID 22 RDT, ID 24 H-RDT).

    Contracts:
      - ID 22 (RDT, Dojo & Twin): noise 64x128, scored channels 14, width 2048, NFE=5,
        readout `model.final_layer.ffn_final`, DDPM/DPM-Solver scheduler.
      - ID 24 (H-RDT, Dojo): noise 16x14, scored channels 14, width 8704, NFE=5,
        readout `model.action_decoder.ffn.fc2`, freshly initialized action I/O modules.
    """

    SUPPORTED_IDS = (22, 24)

    def __init__(
        self,
        policy: torch.nn.Module,
        contract: ModelConfigContract,
        *,
        fsdp_root: torch.nn.Module | None = None,
    ) -> None:
        if contract.model_id not in self.SUPPORTED_IDS:
            raise ValueError(f"DiffusionRDTAdapter supports IDs {self.SUPPORTED_IDS}, got {contract.model_id}.")
        self.policy = policy
        self.contract = contract
        self.fsdp_root = fsdp_root or policy
        self.head_module = resolve_dotted_module(policy, contract.readout_module)

    def sample_noise_bank(self, n_queries: int = 16, seed: int = 613020, device: torch.device | str = "cuda") -> torch.Tensor:
        """Draw N standard Gaussian diffusion initial noise samples [N, horizon, channels]."""
        gen = torch.Generator(device=device).manual_seed(int(seed))
        return torch.randn(
            (n_queries, self.contract.noise_horizon, self.contract.noise_channels),
            generator=gen,
            device=device,
            dtype=torch.float32,
        )

    def capture_first_step(
        self,
        forward_fn: Callable[[], Any],
        noise: torch.Tensor,
        *,
        stop_after_call: int | None = 1,
    ) -> dict[str, Any]:
        """Record pre-head H on the first denoiser call, cleanly unwinding FSDP if present."""
        started = time.monotonic()
        q_view = slice_q_scored_view(noise, self.contract)
        injected = noise[None] if noise.ndim == 2 else noise

        recorded: list[dict[str, torch.Tensor]] = []
        live: dict[str, torch.Tensor] = {}
        handles: list[Any] = []

        def _pre_head(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
            h_in = args[0]
            if isinstance(h_in, torch.Tensor):
                live["H"] = slice_first4_positions(
                    h_in, self.contract.noise_horizon, self.contract.action_q_time_indices
                ).detach().float().clone()

        def _post_head(_mod: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            y_out = output[0] if isinstance(output, (tuple, list)) else output
            rec = {"H": live["H"]}
            if isinstance(y_out, torch.Tensor):
                rec["Y"] = y_out.detach().float().clone()
            recorded.append(rec)
            if stop_after_call is not None and len(recorded) >= stop_after_call:
                raise FirstEvaluationReady()

        handles.append(self.head_module.register_forward_pre_hook(_pre_head))
        handles.append(self.head_module.register_forward_hook(_post_head))

        orig_dispatch = self.fsdp_root.forward

        def _fsdp_epilogue_safe_forward(*args: Any, **kwargs: Any) -> Any:
            try:
                return orig_dispatch(*args, **kwargs)
            except FirstEvaluationReady:
                # Return carrier tensor so FSDP forward epilogue restores sharded params cleanly.
                return recorded[-1].get("Y", recorded[-1]["H"])

        self.fsdp_root.forward = _fsdp_epilogue_safe_forward  # type: ignore[method-assign]
        try:
            with torch.no_grad(), GaussianOverride(injected, self.policy.parameters()):
                forward_fn()
        except FirstEvaluationReady:
            pass
        finally:
            self.fsdp_root.forward = orig_dispatch  # type: ignore[method-assign]
            for handle in handles:
                handle.remove()

        if not recorded:
            raise RuntimeError(f"Diffusion head {self.contract.readout_module!r} was not invoked.")
        return {
            "Q_view": q_view,
            "H_first": recorded[0]["H"][0],
            "Y_first": recorded[0].get("Y")[0] if recorded[0].get("Y") is not None else None,
            "calls": recorded,
            "seconds": time.monotonic() - started,
        }

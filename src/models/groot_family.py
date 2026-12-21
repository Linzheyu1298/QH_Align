"""Eagle/GR00T DiT family adapters: GR00T N1.7/N1.6/N1.5 (5, 25, 27), RLDX-1 (30), ABot-M0 (34), StarVLA (47)."""
from __future__ import annotations

from typing import Any, Callable

import torch

from alignment.controls import GaussianOverride

from .hook_runner import ActionHeadHookRunner, slice_q_scored_view
from .registry import ModelConfigContract


class GrootFamilyAdapter:
    """Unified simulation adapter for Eagle/GR00T-style DiT action heads (NFE=4).

    Covers:
      - ID 5:  GR00T N1.7 (Dojo arx_x5_sim base & 60k seed-0 specialized; Coliseum I/M/S/R)
               Readout: `action_head.model.proj_out_2` (width 1536, noise 40x132, NFE=4).
      - ID 25: GR00T N1.6 (Casa365) -- `action_head.model.proj_out_2` (width 1536, noise 50x128, NFE=4).
      - ID 27: GR00T N1.5 (Casa365) -- `action_head.model.proj_out_2` (width 1536, noise 16x32, NFE=4).
      - ID 30: RLDX-1 (Casa365) -- `action_model.model.proj_out_2` (width 1536, noise 16x64, NFE=4).
      - ID 34: ABot-M0 (Dojo & Twin) -- `action_model.model.proj_out_2` (width 768, noise 16x14, NFE=4).
      - ID 47: StarVLA-GR00T (Dojo) -- `action_model.action_decoder.layer2` (width 1024, noise 50x14, NFE=4).

    Flow-matching contract:
      - Native Euler time runs from t=0.0 (noise) to t=1.0 (clean), target velocity v = actions - noise.
      - First-call clean estimate at t=0: U_clean = x_t + (1 - t) * Y.
    """

    SUPPORTED_IDS = (5, 25, 27, 30, 34, 47)

    def __init__(
        self,
        policy: torch.nn.Module,
        contract: ModelConfigContract,
        *,
        enable_depth_taps: bool = False,
    ) -> None:
        if contract.model_id not in self.SUPPORTED_IDS:
            raise ValueError(f"GrootFamilyAdapter supports IDs {self.SUPPORTED_IDS}, got {contract.model_id}.")
        self.policy = policy
        self.contract = contract
        blocks = self._locate_dit_blocks(policy)
        self.hook_runner = ActionHeadHookRunner(
            policy,
            contract,
            action_blocks=blocks,
            enable_depth_taps=enable_depth_taps,
        )

    @staticmethod
    def _locate_dit_blocks(policy: torch.nn.Module) -> torch.nn.ModuleList | None:
        for attr_chain in (
            ("action_head", "model", "transformer_blocks"),
            ("action_model", "model", "transformer_blocks"),
            ("action_model", "transformer_blocks"),
        ):
            cur: Any = policy
            for name in attr_chain:
                cur = getattr(cur, name, None)
                if cur is None:
                    break
            if isinstance(cur, torch.nn.ModuleList):
                return cur
        return None

    def sample_noise_bank(self, n_queries: int = 16, seed: int = 613020, device: torch.device | str = "cuda") -> torch.Tensor:
        """Draw N standard Gaussian action noise samples matching the native DiT shape."""
        gen = torch.Generator(device=device).manual_seed(int(seed))
        return torch.randn(
            (n_queries, self.contract.noise_horizon, self.contract.noise_channels),
            generator=gen,
            device=device,
            dtype=torch.float32,
        )

    @staticmethod
    def clean_estimate(x_t: torch.Tensor, timestep: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """Compute native GR00T-family clean action estimate x_t + (1 - t) * v_t."""
        t = timestep.float().reshape(-1)[0]
        return x_t.float() + (1.0 - t) * velocity.float()

    def capture_first_step(
        self,
        forward_fn: Callable[[], Any],
        noise: torch.Tensor,
        *,
        stop_after_call: int | None = 1,
    ) -> dict[str, Any]:
        """Run one frozen observation under fixed initial noise `noise` and return (Q_view, H_first)."""
        q_view = slice_q_scored_view(noise, self.contract)
        injected = noise[None] if noise.ndim == 2 else noise
        with GaussianOverride(injected, self.policy.parameters()):
            rec = self.hook_runner.run_single(forward_fn, stop_after_call=stop_after_call)
        return {
            "Q_view": q_view,
            "H_first": rec["H_first"][0],
            "Y_first": rec["Y_first"][0] if rec.get("Y_first") is not None else None,
            "calls": rec["calls"],
            "depth": rec["depth"],
            "seconds": rec["seconds"],
        }

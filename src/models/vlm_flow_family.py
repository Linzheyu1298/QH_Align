"""VLM + Flow-Matching Expert family adapters covering 19 heterogeneous VLA models."""
from __future__ import annotations

from typing import Any, Callable

import torch

from alignment.controls import GaussianOverride, UniformMaskedOverride

from .hook_runner import ActionHeadHookRunner, slice_q_scored_view
from .registry import ModelConfigContract


class VLMFlowFamilyAdapter:
    """Unified simulation adapter for VLM + Flow-Matching Expert VLA architectures.

    Covers all 19 registered models in Table S22 outside OpenPI, GR00T, and RDT:
      - ID 2:  X-VLA (Twin, clean-sample target with gripper logits, `transformer.action_decoder`, NFE=10)
      - ID 3:  MolmoAct2 (Dojo, `action_expert.final_layer.linear`, NFE=10)
      - ID 6:  SmolVLA single-task (Dojo, `model.action_out_proj`, NFE=10)
      - ID 8:  InternVLA-A1 (Dojo & Twin, `action_out_proj`, NFE=10)
      - ID 9:  Galaxea G0 (Dojo, `action_decoder`, NFE=10)
      - ID 10: InternVLA-A1.5 (Dojo, Twin, Coliseum I/M/S/R, `action_out_proj`, NFE=10)
      - ID 11: Galaxea G0.5 (Dojo, `action_expert.output_proj`, NFE=10)
      - ID 12: GO-1 (Dojo, `final_layer`, NFE=5)
      - ID 13: DM0 (Dojo, `model.action_out_proj`, NFE=10)
      - ID 16: Xiaomi-Robotics-1 (Dojo, Casa365, Coliseum I/M/S/R, `action_output_layer`, NFE=5)
      - ID 17: DM0.5-MEM (Dojo, `_action_output_proj`, NFE=10)
      - ID 18: DM0.5 (Twin, Coliseum I/M/S/R, `_action_output_proj`, NFE=10)
      - ID 19: Xiaomi-Robotics-0 (Dojo, `action_output_layer`, NFE=5)
      - ID 21: Evo-1 (Twin, uniform [-1, 1] masked noise, `action_head.norm_out`, NFE=50)
      - ID 28: GigaBrain-0.7 (Twin, Coliseum I/M/S/R, `action_out_proj`, NFE=10)
      - ID 31: LingBot-VLA-v2 (Twin, Coliseum R, `model.action_out_proj`, NFE=10)
      - ID 32: PRTS (Casa365, `dit_action_head.action_out_proj`, NFE=5)
      - ID 50: Hy-Embodied-0.5-VLA (Dojo, `model.action_out_proj`, NFE=10)
      - ID 56: LingBot-VLA (Dojo, `model.action_out_proj`, NFE=10)
    """

    SUPPORTED_IDS = (2, 3, 6, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 21, 28, 31, 32, 50, 56)
    UNIFORM_NOISE_IDS = frozenset((21,))

    def __init__(
        self,
        policy: torch.nn.Module,
        contract: ModelConfigContract,
        *,
        enable_depth_taps: bool = False,
    ) -> None:
        if contract.model_id not in self.SUPPORTED_IDS:
            raise ValueError(f"VLMFlowFamilyAdapter does not handle model ID {contract.model_id}.")
        self.policy = policy
        self.contract = contract
        blocks = self._discover_action_blocks(policy)
        self.hook_runner = ActionHeadHookRunner(
            policy,
            contract,
            action_blocks=blocks,
            enable_depth_taps=enable_depth_taps,
        )

    @staticmethod
    def _discover_action_blocks(policy: torch.nn.Module) -> torch.nn.ModuleList | None:
        candidates: list[tuple[str, torch.nn.ModuleList]] = []
        for name, mod in policy.named_modules():
            low = name.lower()
            if isinstance(mod, torch.nn.ModuleList) and len(mod) > 1:
                if any(k in low for k in ("action", "dit", "expert", "transformer")) and not any(
                    k in low for k in ("vision", "visual", "language", "vlm")
                ):
                    candidates.append((name, mod))
        if not candidates:
            return None
        candidates.sort(key=lambda item: ("action" not in item[0].lower(), len(item[0])))
        return candidates[0][1]

    def sample_noise_bank(self, n_queries: int = 16, seed: int = 613020, device: torch.device | str = "cuda") -> torch.Tensor:
        """Draw N native initial noise samples (Gaussian for flow models; Uniform[-1,1] for Evo-1)."""
        gen = torch.Generator(device=device).manual_seed(int(seed))
        shape = (n_queries, self.contract.noise_horizon, self.contract.noise_channels)
        if self.contract.model_id in self.UNIFORM_NOISE_IDS:
            return 2.0 * torch.rand(shape, generator=gen, device=device, dtype=torch.float32) - 1.0
        return torch.randn(shape, generator=gen, device=device, dtype=torch.float32)

    def capture_first_step(
        self,
        forward_fn: Callable[[], Any],
        noise: torch.Tensor,
        *,
        stop_after_call: int | None = 1,
    ) -> dict[str, Any]:
        """Run one observation under fixed initial noise `noise` and return scored (Q_view, H_first)."""
        q_view = slice_q_scored_view(noise, self.contract)
        injected = noise[None] if noise.ndim == 2 else noise
        override_cls = UniformMaskedOverride if self.contract.model_id in self.UNIFORM_NOISE_IDS else GaussianOverride
        with override_cls(injected, self.policy.parameters()):
            rec = self.hook_runner.run_single(forward_fn, stop_after_call=stop_after_call)
        return {
            "Q_view": q_view,
            "H_first": rec["H_first"][0],
            "Y_first": rec["Y_first"][0] if rec.get("Y_first") is not None else None,
            "calls": rec["calls"],
            "depth": rec["depth"],
            "seconds": rec["seconds"],
        }

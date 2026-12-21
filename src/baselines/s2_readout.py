"""Observation-only native sensory readouts (P3-VT / encoder conditions) for S^2 baseline."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Iterator

import torch


class ReadoutUnavailable(RuntimeError):
    """Raised when a candidate's registered sensory representation cannot be observed."""


class SensoryPrefixComplete(Exception):
    """Internal control-flow signal stopping inference immediately after recording P3-VT."""


@dataclass(frozen=True)
class ReadoutSpec:
    model_id: int
    family: str
    position: str
    mask_scope: str
    module_path: str
    exclude_action_state_tokens: bool = True


# Observation-only sensory endpoints for the 31 simulation VLA models.
SENSORY_READOUT_SPECS: dict[int, ReadoutSpec] = {
    1: ReadoutSpec(1, "openpi", "P3-VT", "image_task_span", "paligemma_with_expert.paligemma.language_model.model.norm"),
    2: ReadoutSpec(2, "xvla", "P3-VT", "native_prefix", "vlm.language_model.model.norm"),
    3: ReadoutSpec(3, "molmoact2", "P3-VT", "native_prefix", "model.transformer.ln_f"),
    4: ReadoutSpec(4, "openpi", "P3-VT", "native_prefix", "paligemma_with_expert.paligemma.language_model.model.norm"),
    5: ReadoutSpec(5, "groot", "P3-VT", "native_prefix", "backbone.eagle_model.language_model.model.norm"),
    6: ReadoutSpec(6, "smolvla", "P3-VT", "image_task_span", "model.vlm_with_expert.vlm.text_model.norm"),
    8: ReadoutSpec(8, "internvla", "P3-VT", "image_task_span", "vlm.model.language_model.norm"),
    9: ReadoutSpec(9, "galaxea_g0", "P3-VT", "native_prefix", "vlm.language_model.model.norm"),
    10: ReadoutSpec(10, "internvla", "P3-VT", "image_task_span", "vlm.model.language_model.norm"),
    11: ReadoutSpec(11, "galaxea_g05", "P3-VT", "image_task_span", "vlm.language_model.model.norm"),
    12: ReadoutSpec(12, "go1", "P3-VT", "image_task_span", "vlm.language_model.model.norm"),
    13: ReadoutSpec(13, "dm0", "P3-VT", "image_task_span", "model.vlm.language_model.model.norm"),
    14: ReadoutSpec(14, "openpi_jax", "P3-VT", "image_task_span", "PaliGemma.llm.final_norm"),
    15: ReadoutSpec(15, "openpi_jax", "P3-VT", "image_task_span", "PaliGemma.llm.final_norm"),
    16: ReadoutSpec(16, "xiaomi_xr", "P3-VT", "native_prefix", "vlm.model.norm"),
    17: ReadoutSpec(17, "dm05", "P3-VT", "image_task_span", "vlm.language_model.model.norm"),
    18: ReadoutSpec(18, "dm05", "P3-VT", "image_task_span", "vlm.language_model.model.norm"),
    19: ReadoutSpec(19, "xiaomi_xr", "P3-VT", "native_prefix", "vlm.model.norm"),
    21: ReadoutSpec(21, "evo1", "P3-VT", "native_prefix", "vlm.language_model.model.norm"),
    22: ReadoutSpec(22, "rdt", "native_observation_condition", "image_task_span", "img_adaptor+lang_adaptor"),
    24: ReadoutSpec(24, "hrdt", "native_observation_condition", "image_task_span", "img_adaptor+lang_adaptor"),
    25: ReadoutSpec(25, "groot", "P3-VT", "native_prefix", "backbone.eagle_model.language_model.model.norm"),
    27: ReadoutSpec(27, "groot", "P3-VT", "native_prefix", "backbone.eagle_model.language_model.model.norm"),
    28: ReadoutSpec(28, "gigabrain", "P3-VT", "image_task_span", "vlm.language_model.model.norm"),
    30: ReadoutSpec(30, "rldx1", "P3-VT", "compressed_visual_language_prefix", "backbone.qwen_model.model.language_model.norm"),
    31: ReadoutSpec(31, "lingbot", "P3-VT", "image_task_span", "model.qwenvl_with_expert.qwenvl.model.norm"),
    32: ReadoutSpec(32, "prts", "P3-VT", "image_task_span", "language_model.norm"),
    34: ReadoutSpec(34, "abot_m0", "P3-VT", "image_task_span", "vlm.model.language_model.norm"),
    47: ReadoutSpec(47, "starvla_groot", "P3-VT", "image_task_span", "vlm.model.language_model.norm"),
    50: ReadoutSpec(50, "hy_embodied", "P3-VT", "image_task_span", "model.vlm.language_model.model.norm"),
    56: ReadoutSpec(56, "lingbot", "P3-VT", "image_task_span", "model.qwenvl_with_expert.qwenvl.model.norm"),
}


def resolve_module(root: Any, path: str) -> Any:
    """Resolve a dotted attribute/index module path on a PyTorch model."""
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute FP32 masked arithmetic mean of observation token representations."""
    if hidden.ndim != 3:
        raise ValueError(f"Expected 3D token tensor [B, L, D], got {tuple(hidden.shape)}.")
    if mask is None:
        mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
    else:
        mask = mask.to(device=hidden.device, dtype=torch.bool)
    count = mask.sum(dim=-1)
    pooled = (hidden.detach().float() * mask[..., None]).sum(dim=-2) / count.clamp_min(1)[..., None]
    norms = pooled.norm(dim=-1)
    valid = (count > 0) & (norms > 0) & torch.isfinite(pooled).all(dim=-1)
    if not bool(valid.all()):
        raise ReadoutUnavailable("Empty, zero-norm, or nonfinite sensory representation.")
    return pooled, {"token_count": count.cpu().tolist(), "pre_l2_norm": norms.cpu().tolist()}


def extract_token_tensor(output: Any) -> torch.Tensor:
    """Extract the 3D token tensor from common HF / custom VLM module outputs."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
        return output.last_hidden_state
    if isinstance(output, dict):
        for key in ("backbone_features", "last_hidden_state", "hidden_states"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
            if key == "hidden_states" and isinstance(val, (tuple, list)) and val:
                return val[-1]
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise ReadoutUnavailable("Sensory readout module did not return a token tensor.")


class S2Readout:
    """Unified observation-only sensory readout wrapper for computing S^2 across 31 VLA models."""

    def __init__(self, model_id: int, policy: torch.nn.Module | Any, *, stop_after_record: bool = True) -> None:
        if model_id not in SENSORY_READOUT_SPECS:
            raise KeyError(f"Model ID {model_id} has no registered simulation S^2 sensory readout.")
        self.model_id = int(model_id)
        self.policy = policy
        self.spec = SENSORY_READOUT_SPECS[self.model_id]
        self.stop_after_record = stop_after_record
        self._records: list[tuple[torch.Tensor, dict[str, Any]]] = []
        self.contract = {
            **asdict(self.spec),
            "h": 7,
            "k": 10,
            "reduction": "FP32 masked arithmetic mean of observation tokens; cosine Gram in s2_metric",
            "action_H_substitution": False,
        }

    @contextmanager
    def observe(self, token_mask: torch.Tensor | None = None) -> Iterator["S2Readout"]:
        """Attach read-only forward hook to record the sensory token mean without modifying outputs."""
        self._records = []
        handles: list[Any] = []

        if self.spec.position == "native_observation_condition":
            # Separate visual + text condition adaptors (RDT ID 22, H-RDT ID 24).
            parts: dict[str, torch.Tensor] = {}

            def _make_hook(slot: str):
                def _hook(_mod: Any, _args: Any, out: Any) -> None:
                    t = extract_token_tensor(out)
                    if slot not in parts:
                        parts[slot] = t.detach().float()
                    if "img" in parts and "lang" in parts and not self._records:
                        combined = torch.cat([parts["img"], parts["lang"]], dim=1)
                        self._records.append(masked_mean(combined, None))
                        if self.stop_after_record:
                            raise SensoryPrefixComplete()

                return _hook

            handles.append(resolve_module(self.policy, "img_adaptor").register_forward_hook(_make_hook("img")))
            handles.append(resolve_module(self.policy, "lang_adaptor").register_forward_hook(_make_hook("lang")))
        else:
            target = resolve_module(self.policy, self.spec.module_path)

            def _vlm_hook(_mod: Any, _args: Any, out: Any) -> None:
                if self._records:
                    return
                tokens = extract_token_tensor(out)
                mask = token_mask if (token_mask is not None and token_mask.shape == tokens.shape[:2]) else None
                self._records.append(masked_mean(tokens, mask))
                if self.stop_after_record:
                    raise SensoryPrefixComplete()

            handles.append(target.register_forward_hook(_vlm_hook))

        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()

    def recorded_vector(self) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return the recorded [D] sensory representation vector and diagnostics."""
        if len(self._records) != 1:
            raise ReadoutUnavailable(
                f"Expected 1 sensory readout for model {self.model_id}, recorded {len(self._records)}."
            )
        pooled, diag = self._records[0]
        return pooled[0], diag

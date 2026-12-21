"""Mechanism controls: shuffled pairing, variance equalization, and noise-coordinate swaps."""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Iterable

import torch

from .qh_align import linear_cka
from historical_settings import EQUALIZED_PHI_Q


def shuffled_pairing_scores(
    q_blocks: torch.Tensor,
    h_blocks: torch.Tensor,
    *,
    draws: int = 128,
    seed: int = 6140501,
) -> torch.Tensor:
    """Compute mean FP64 linear CKA over independent row/column permutations of H within each block.

    Preserves the marginal Gram spectra of Q and H while destroying true (o, q) correspondence
    (Supplement Sec. S7.1, Table S19).
    """
    device = h_blocks.device
    n = int(h_blocks.shape[-1])
    gen = torch.Generator(device=device).manual_seed(int(seed))
    scores = []
    for _ in range(draws):
        perm = torch.randperm(n, generator=gen, device=device)
        h_perm = h_blocks[..., perm[:, None], perm[None, :]]
        val, _, _, _, _ = linear_cka(q_blocks, h_perm)
        scores.append(val.mean(dim=-1))
    return torch.stack(scores, dim=0).mean(dim=0)


def equalize_q_variance(h_grid: torch.Tensor, target_phi_q: float = EQUALIZED_PHI_Q) -> torch.Tensor:
    """Rescale ANOVA noise main-effect vs observation+interaction components so phi_Q = target_phi_q.

    Input h_grid has shape [N, N, ...]. Operates in FP64 on CUDA (Supplement Sec. S7.1, Table S19).
    """
    if not 0.0 < target_phi_q < 1.0:
        raise ValueError("target_phi_q must lie strictly inside (0, 1).")
    shape = h_grid.shape
    n = int(shape[0])
    x = h_grid.reshape(n, n, -1).to(torch.float64)
    tiny = torch.finfo(torch.float64).tiny

    grand = x.mean(dim=(0, 1), keepdim=True)
    obs_eff = x.mean(dim=1, keepdim=True) - grand
    q_eff = x.mean(dim=0, keepdim=True) - grand
    inter_eff = x - grand - obs_eff - q_eff
    non_q = obs_eff + inter_eff

    q_energy = q_eff.square().sum() / n
    non_q_energy = non_q.square().sum() / (n * n)
    if float(q_energy) <= tiny or float(non_q_energy) <= tiny:
        return x.reshape(shape)

    scale_q = (target_phi_q / q_energy).sqrt()
    scale_non_q = ((1.0 - target_phi_q) / non_q_energy).sqrt()
    equalized = grand + scale_q * q_eff + scale_non_q * non_q
    return equalized.reshape(shape)


class GaussianOverride(AbstractContextManager):
    """Replace the first native Gaussian action-noise draw matching the target shape."""

    def __init__(self, value: torch.Tensor, protected_parameters: Iterable[torch.nn.Parameter] = ()) -> None:
        self.value = value.detach()
        self.shape = tuple(value.shape)
        self.protected = {p.data_ptr() for p in protected_parameters}
        self.events: list[dict[str, Any]] = []
        self.replaced = 0
        self.originals: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> "GaussianOverride":
        for owner, name in (
            (torch, "randn"),
            (torch, "randn_like"),
            (torch, "normal"),
            (torch.Tensor, "normal_"),
        ):
            original = getattr(owner, name)
            self.originals.append((owner, name, original))

            def call(*args: Any, _orig: Any = original, _name: str = name, **kwargs: Any) -> Any:
                output = _orig(*args, **kwargs)
                if not isinstance(output, torch.Tensor):
                    return output
                matching = tuple(output.shape) == self.shape or (
                    len(self.shape) == 3 and self.shape[0] == 1 and tuple(output.shape) == self.shape[1:]
                )
                replace = matching and self.replaced == 0
                self.events.append(
                    {
                        "api": _name,
                        "shape": list(output.shape),
                        "dtype": str(output.dtype),
                        "device": str(output.device),
                        "matches_target_shape": matching,
                        "replaced": replace,
                    }
                )
                if replace:
                    if output.data_ptr() in self.protected:
                        raise RuntimeError("Gaussian draw aliases a frozen model parameter.")
                    with torch.no_grad():
                        output.copy_(self.value.reshape(output.shape).to(device=output.device, dtype=output.dtype))
                    self.replaced += 1
                return output

            setattr(owner, name, call)
        return self

    def __exit__(self, *exc: Any) -> bool:
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
        return False


class UniformMaskedOverride(AbstractContextManager):
    """Override native uniform [-1, 1] action noise draws (used by Evo-1 ID 21)."""

    def __init__(self, value: torch.Tensor, protected_parameters: Iterable[torch.nn.Parameter] = ()) -> None:
        self.value = (value.detach() + 1.0) / 2.0
        self.shape = tuple(value.shape)
        self.flat = (value.shape[0], value.numel() // value.shape[0])
        self.protected = {p.data_ptr() for p in protected_parameters}
        self.events: list[dict[str, Any]] = []
        self.replaced = 0
        self.originals: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> "UniformMaskedOverride":
        for owner, name in ((torch, "rand"), (torch, "rand_like"), (torch.Tensor, "uniform_")):
            original = getattr(owner, name)
            self.originals.append((owner, name, original))

            def call(*args: Any, _orig: Any = original, _name: str = name, **kwargs: Any) -> Any:
                output = _orig(*args, **kwargs)
                if not isinstance(output, torch.Tensor):
                    return output
                matching = tuple(output.shape) in (self.shape, self.flat)
                replace = matching and self.replaced == 0
                self.events.append(
                    {
                        "api": _name,
                        "shape": list(output.shape),
                        "dtype": str(output.dtype),
                        "device": str(output.device),
                        "matches_target_shape": matching,
                        "replaced": replace,
                    }
                )
                if replace:
                    if output.data_ptr() in self.protected:
                        raise RuntimeError("Uniform draw aliases a frozen model parameter.")
                    with torch.no_grad():
                        output.copy_(self.value.reshape(output.shape).to(device=output.device, dtype=output.dtype))
                    self.replaced += 1
                return output

            setattr(owner, name, call)
        return self

    def __exit__(self, *exc: Any) -> bool:
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
        return False


def coordinate_masks(value: torch.Tensor, contract: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Partition action-noise coordinates into scored prefix, other times, and other channels."""
    if value.ndim not in (2, 3) or (value.ndim == 3 and value.shape[0] != 1):
        raise ValueError(f"Expected noise shape [T, C] or [1, T, C], got {tuple(value.shape)}.")
    horizon, channels_total = int(value.shape[-2]), int(value.shape[-1])
    device = value.device
    channels = torch.tensor(contract["effective_channels"], device=device, dtype=torch.long)
    times = contract.get("action_Q_time_indices") or list(range(horizon))
    prefix_times = torch.tensor(times[:4], device=device, dtype=torch.long)
    if len(prefix_times) != 4 or int(channels.max()) >= channels_total or int(prefix_times.max()) >= horizon:
        raise ValueError("Invalid action_Q_time_indices or effective_channels in model contract.")

    effective = torch.zeros(channels_total, device=device, dtype=torch.bool)
    effective[channels] = True
    prefix = torch.zeros((horizon, channels_total), device=device, dtype=torch.bool)
    prefix[prefix_times[:, None], channels[None, :]] = True
    other_times = effective[None, :].expand(horizon, -1) & ~prefix
    other_channels = ~effective[None, :].expand(horizon, -1)

    if value.ndim == 3:
        prefix = prefix[None]
        other_times = other_times[None]
        other_channels = other_channels[None]
    return {
        "prefix": prefix,
        "other_times": other_times,
        "other_channels": other_channels,
        "complement": other_times | other_channels,
    }


def hybrid_noise_banks(
    base: torch.Tensor,
    fresh: torch.Tensor,
    masks: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Construct pick-freeze hybrid noise banks swapping prefix vs complement coordinates."""
    if base.shape != fresh.shape:
        raise ValueError(f"Noise bank shapes must match: {tuple(base.shape)} vs {tuple(fresh.shape)}.")
    return {
        "base": base,
        "other_times": torch.where(masks["other_times"], fresh, base),
        "other_channels": torch.where(masks["other_channels"], fresh, base),
        "complement": torch.where(masks["complement"], fresh, base),
        "prefix": torch.where(masks["prefix"], fresh, base),
        "fresh": fresh,
    }


def velocity_response_metrics(
    q_base: torch.Tensor,
    q_fresh: torch.Tensor,
    v_base: torch.Tensor,
    v_prefix_swap: torch.Tensor,
    h_base: torch.Tensor,
    h_complement_swap: torch.Tensor,
    h_fresh: torch.Tensor,
) -> dict[str, float]:
    """Compute Supplement Table S20 first-call response diagnostics for base vs specialized models.

    Quantifies:
      - velocity_response_slope: least-squares slope of delta_v on delta_q (ideal flow target = -1)
      - relative_sq_deviation: ||delta_v + delta_q||^2 / ||delta_q||^2
      - complement_h_response: ||h_complement - h_base||^2 / ||h_fresh - h_base||^2
    """
    dq = (q_fresh - q_base).reshape(-1).to(torch.float64)
    dv = (v_prefix_swap - v_base).reshape(-1).to(torch.float64)
    tiny = torch.finfo(torch.float64).tiny

    dq_sq = dq.square().sum().clamp_min(tiny)
    slope = float((dv * dq).sum() / dq_sq)
    rel_sq_dev = float((dv + dq).square().sum() / dq_sq)

    hb = h_base.reshape(h_base.shape[0], -1).to(torch.float64)
    hc = h_complement_swap.reshape(h_complement_swap.shape[0], -1).to(torch.float64)
    hf = h_fresh.reshape(h_fresh.shape[0], -1).to(torch.float64)
    hb = hb / hb.norm(dim=-1, keepdim=True).clamp_min(tiny)
    hc = hc / hc.norm(dim=-1, keepdim=True).clamp_min(tiny)
    hf = hf / hf.norm(dim=-1, keepdim=True).clamp_min(tiny)
    comp_resp = float((hc - hb).square().sum() / (hf - hb).square().sum().clamp_min(tiny))

    return {
        "velocity_response_slope": slope,
        "normalized_H_complement_response": comp_resp,
        "relative_sq_deviation_velocity_change": rel_sq_dev,
    }

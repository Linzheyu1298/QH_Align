"""Tie-aware FP64 ranking metrics on CUDA: Spearman rho, Kendall tau-b, MMRV, RBO_EXT, LCS."""
from __future__ import annotations

from math import comb, isfinite
from typing import Any

import torch

TIE_SEED = 613501


def ranks(x: torch.Tensor) -> torch.Tensor:
    """Compute average ranks along the last dimension (0-indexed; exact ties share mean rank)."""
    xf = x.to(torch.float64)
    greater = (xf.unsqueeze(-1) > xf.unsqueeze(-2)).sum(dim=-1).to(torch.float64)
    equal = (xf.unsqueeze(-1) == xf.unsqueeze(-2)).sum(dim=-1).to(torch.float64)
    return greater + (equal - 1.0) / 2.0


def pearson_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Batched FP64 Pearson correlation along the last dimension."""
    xf = x.to(torch.float64)
    yf = y.to(torch.float64)
    xc = xf - xf.mean(dim=-1, keepdim=True)
    yc = yf - yf.mean(dim=-1, keepdim=True)
    denom = xc.square().sum(dim=-1).sqrt() * yc.square().sum(dim=-1).sqrt()
    return torch.where(denom > 0, (xc * yc).sum(dim=-1) / denom.clamp_min(1e-30), torch.nan)


def rank_metrics(x: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    """Compute Spearman rho, Kendall tau-b, and strict-greater MMRV on CUDA in FP64."""
    xf = x.to(torch.float64)
    yf = y.to(torch.float64)
    if xf.shape != yf.shape:
        xf, yf = torch.broadcast_tensors(xf, yf)
    n = int(xf.shape[-1])
    dx = xf.unsqueeze(-1) - xf.unsqueeze(-2)
    dy = yf.unsqueeze(-1) - yf.unsqueeze(-2)
    upper = torch.triu(torch.ones((n, n), device=xf.device, dtype=torch.bool), diagonal=1)
    sx = dx.sign()
    sy = dy.sign()
    num = (sx * sy)[..., upper].sum(dim=-1)
    den = ((sx[..., upper] != 0).sum(dim=-1) * (sy[..., upper] != 0).sum(dim=-1)).to(torch.float64).sqrt()
    mismatch = (dx > 0) != (dy > 0)
    mmrv = torch.where(mismatch, dy.abs(), 0.0).amax(dim=-1).mean(dim=-1)
    return {
        "spearman": pearson_correlation(ranks(xf), ranks(yf)),
        "kendall_tau_b": torch.where(den > 0, num / den.clamp_min(1e-30), torch.nan),
        "mmrv": mmrv,
        "score_tied_pairs": (dx[..., upper] == 0).sum(dim=-1),
        "ability_tied_pairs": (dy[..., upper] == 0).sum(dim=-1),
        "model_count": n,
    }


def prefix_membership(scores: torch.Tensor) -> torch.Tensor:
    """Exact expected prefix membership matrix P[depth d, item i] under uniform tie breaking."""
    xf = scores.to(torch.float64)
    above = (xf[..., None, :] > xf[..., :, None]).sum(dim=-1)
    tied = (xf[..., None, :] == xf[..., :, None]).sum(dim=-1)
    depth = torch.arange(1, xf.shape[-1] + 1, device=xf.device, dtype=torch.float64)
    return ((depth[:, None] - above[..., None, :]) / tied[..., None, :]).clamp(0.0, 1.0)


def rbo_expected(x: torch.Tensor, y: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """Exact expected finite-list RBO_EXT (Webber, Moffat, Zobel 2010) under ties.

    RBO_EXT(p) = (1 - p) * sum_{d=1}^n p^(d-1) A_d + p^n * A_n.
    """
    n = int(x.shape[-1])
    px = prefix_membership(x)
    py = prefix_membership(y)
    depth = torch.arange(1, n + 1, device=x.device, dtype=torch.float64)
    agreement = (px * py).sum(dim=-1) / depth
    weights = torch.pow(torch.tensor(p, device=x.device, dtype=torch.float64), depth - 1.0)
    return (1.0 - p) * (agreement * weights).sum(dim=-1) + (p**n) * agreement[..., -1]


def strict_orders(scores: torch.Tensor, draws: int = 1, seed: int = TIE_SEED) -> torch.Tensor:
    """Sample outcome-independent strict total orders consistent with score ties."""
    if scores.ndim != 1:
        raise ValueError("strict_orders expects a 1D model score vector.")
    gen = torch.Generator(device=scores.device).manual_seed(int(seed))
    priority = torch.rand((draws, len(scores)), device=scores.device, generator=gen, dtype=torch.float64)
    ids = priority.argsort(dim=-1)
    values = scores[ids]
    return ids.gather(-1, values.argsort(dim=-1, descending=True, stable=True))


def lcs_lengths(order: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Exact permutation Longest Common Subsequence length via batched CUDA LIS."""
    if order.ndim == 1:
        order = order[None, :]
    if reference.ndim == 1:
        reference = reference.expand(len(order), -1)
    elif len(reference) == 1:
        reference = reference.expand(len(order), -1)
    n = int(order.shape[-1])
    inverse = torch.empty_like(reference)
    inverse.scatter_(1, reference, torch.arange(n, device=order.device, dtype=order.dtype).expand_as(reference))
    sequence = inverse.gather(1, order)
    dp = torch.ones_like(sequence)
    for i in range(1, n):
        dp[:, i] = 1 + torch.where(sequence[:, :i] < sequence[:, i : i + 1], dp[:, :i], 0).amax(dim=-1)
    return dp.amax(dim=-1)


def topk_regret(x: torch.Tensor, y: torch.Tensor, k: int = 1, universe_y: torch.Tensor | None = None) -> dict[str, Any]:
    """Exact expected top-k regret (exclusion loss) with uniform without-replacement tie sampling."""
    if x.ndim != 1 or y.ndim != 1 or x.numel() != y.numel() or x.numel() == 0:
        raise ValueError("topk_regret requires non-empty 1D vectors of equal length.")
    xf = x.to(torch.float64)
    yf = y.to(torch.float64)
    n = int(xf.numel())
    k = min(int(k), n)
    boundary = xf.topk(k).values[-1]
    fixed = yf[xf > boundary]
    pool = yf[xf == boundary]
    rem = k - int(fixed.numel())
    fixed_best = float(fixed.max().item()) if fixed.numel() else -float("inf")
    unique_vals = pool.unique(sorted=True)
    denom = comb(int(pool.numel()), rem)
    prev_cdf = 0.0
    expected_best = 0.0
    for val in unique_vals.tolist():
        count = int((pool <= val).sum().item())
        cdf = comb(count, rem) / denom if count >= rem else 0.0
        expected_best += max(val, fixed_best) * (cdf - prev_cdf)
        prev_cdf = cdf
    selected_mean = (float(fixed.sum().item()) + rem * float(pool.mean().item())) / k
    full = yf if universe_y is None else universe_y.to(torch.float64)
    best = float(full.max().item())
    return {
        "k": k,
        "expected_best_selected_ability": expected_best,
        "expected_mean_selected_ability": selected_mean,
        "fullset_best_ability": best,
        "regret_pp": best - expected_best,
        "mean_regret_pp": best - selected_mean,
    }


def ranking_summary(scores: torch.Tensor, ability: torch.Tensor, p: float = 0.5) -> dict[str, Any]:
    """Compute Table 1 / Figure 3 summary metrics: Spearman rho, RBO(p), direct R(1,0), top-2 exclusion."""
    metrics = rank_metrics(scores, ability)
    rho = float(metrics["spearman"].item())
    rbo = float(rbo_expected(scores, ability, p=p).item())
    r1 = topk_regret(scores, ability, k=1)["regret_pp"]
    excl2 = topk_regret(scores, ability, k=2)["regret_pp"]
    return {
        "spearman_rho": rho if isfinite(rho) else None,
        "spearman_valid": isfinite(rho),
        "kendall_tau_b": float(metrics["kendall_tau_b"].item()) if isfinite(float(metrics["kendall_tau_b"].item())) else None,
        "mmrv": float(metrics["mmrv"].item()),
        "rbo_p05": rbo,
        "direct_regret_pp": r1,
        "top_two_exclusion_pp": excl2,
        "model_count": int(ability.numel()),
    }


def random_rank_reference(ability: torch.Tensor, p: float = 0.5) -> dict[str, Any]:
    """Exact expectation of uniform random ordering for Table 1 (RBO, direct R(1,0), top-2 exclusion)."""
    yf = ability.to(torch.float64)
    uniform = torch.ones_like(yf)
    variable = bool((yf != yf[0]).any().item())
    return {
        "spearman_rho": 0.0 if variable else None,
        "spearman_valid": variable,
        "rbo_p05": float(rbo_expected(uniform, yf, p=p).item()),
        "direct_regret_pp": topk_regret(uniform, yf, k=1)["regret_pp"],
        "top_two_exclusion_pp": topk_regret(uniform, yf, k=2)["regret_pp"],
        "model_count": int(yf.numel()),
    }

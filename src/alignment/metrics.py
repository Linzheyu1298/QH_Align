"""Same-row alignment metric ablations in FP64: Linear CKA, mNN, Code CKNNA, Paper CKNNA."""
from __future__ import annotations

import math
from typing import Any

import torch

from .qh_align import linear_cka


def neighbors_mask(kernel: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k nearest neighbors per row (excluding diagonal) with deterministic index tie-break."""
    values = kernel.clone()
    values.diagonal(dim1=-2, dim2=-1).fill_(-torch.inf)
    idx = values.argsort(dim=-1, descending=True, stable=True)[..., :k]
    mask = torch.zeros_like(kernel, dtype=torch.bool).scatter_(-1, idx, True)
    ordered = values.sort(dim=-1, descending=True).values
    boundary_ties = ((values == ordered[..., k - 1 : k]).sum(dim=-1) > 1).sum(dim=-1)
    return mask, boundary_ties


def hsic_unbiased(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC estimator on zero-diagonal matrices (requires n > 3)."""
    n = int(k.shape[-1])
    if n <= 3:
        raise ValueError(f"Unbiased HSIC requires n > 3, got n={n}.")
    k0 = k.clone()
    l0 = l.clone()
    k0.diagonal(dim1=-2, dim2=-1).zero_()
    l0.diagonal(dim1=-2, dim2=-1).zero_()
    return (
        (k0 * l0.transpose(-1, -2)).sum(dim=(-2, -1))
        + k0.sum(dim=(-2, -1)) * l0.sum(dim=(-2, -1)) / ((n - 1) * (n - 2))
        - 2.0 * (k0 @ l0).sum(dim=(-2, -1)) / (n - 2)
    ) / (n * (n - 3))


def mutual_knn(q: torch.Tensor, h: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Mutual k-nearest-neighbor overlap fraction (mNN) on cosine Gram matrices."""
    qf = q.to(torch.float64)
    hf = h.to(torch.float64)
    qm, _ = neighbors_mask(qf, k=k)
    hm, _ = neighbors_mask(hf, k=k)
    both = qm & hm
    score = both.to(torch.float64).sum(dim=(-2, -1)) / (qf.shape[-1] * k)
    valid = torch.isfinite(qf).all(dim=(-2, -1)) & torch.isfinite(hf).all(dim=(-2, -1))
    return score, valid


def code_cknna(q: torch.Tensor, h: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Author-code masked unbiased HSIC CKNNA with +1e-6 denominator stabilization."""
    qf = q.to(torch.float64)
    hf = h.to(torch.float64)
    qm, _ = neighbors_mask(qf, k=k)
    hm, _ = neighbors_mask(hf, k=k)
    both = qm & hm
    cross = hsic_unbiased(qf * both, hf * both)
    aa = hsic_unbiased(qf * qm, qf * qm)
    bb = hsic_unbiased(hf * hm, hf * hm)
    valid = torch.isfinite(aa) & torch.isfinite(bb) & (aa > 0) & (bb > 0) & torch.isfinite(cross)
    denom = (aa * bb).clamp_min(0.0).sqrt()
    return cross / (denom + 1e-6), valid


def paper_cknna_eq16(q: torch.Tensor, h: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Paper-form Eq. 16 CKNNA: row-centered covariance on intersected neighborhoods."""
    qf = q.to(torch.float64)
    hf = h.to(torch.float64)
    qm, _ = neighbors_mask(qf, k=k)
    hm, _ = neighbors_mask(hf, k=k)
    both = qm & hm
    qc = qf - qf.mean(dim=-1, keepdim=True)
    hc = hf - hf.mean(dim=-1, keepdim=True)
    denom = ((qc.square() * qm).sum(dim=(-2, -1)) * (hc.square() * hm).sum(dim=(-2, -1))).sqrt()
    valid = torch.isfinite(denom) & (denom > 0)
    score = torch.where(valid, (qc * hc * both).sum(dim=(-2, -1)) / denom.clamp_min(1e-30), torch.nan)
    return score, valid


def measure_alignment_metrics(
    q: torch.Tensor,
    h: torch.Tensor,
    k: int = 4,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, torch.Tensor]]:
    """Compute all four Fig. 6(f) / Table S18 alignment metrics on identical Gram blocks."""
    qf = q.to(torch.float64)
    hf = h.to(torch.float64)
    qm, q_ties = neighbors_mask(qf, k=k)
    hm, h_ties = neighbors_mask(hf, k=k)
    both = qm & hm

    cka_score, _, cka_valid, _, _ = linear_cka(qf, hf)
    cross = hsic_unbiased(qf * both, hf * both)
    aa = hsic_unbiased(qf * qm, qf * qm)
    bb = hsic_unbiased(hf * hm, hf * hm)
    cknna_valid = torch.isfinite(aa) & torch.isfinite(bb) & (aa > 0) & (bb > 0) & torch.isfinite(cross)
    denom = (aa * bb).clamp_min(0.0).sqrt()

    qc = qf - qf.mean(dim=-1, keepdim=True)
    hc = hf - hf.mean(dim=-1, keepdim=True)
    eq16_den = ((qc.square() * qm).sum(dim=(-2, -1)) * (hc.square() * hm).sum(dim=(-2, -1))).sqrt()
    eq16_valid = torch.isfinite(eq16_den) & (eq16_den > 0)

    metrics = {
        "ordinary_full_CKA": (cka_score, cka_valid),
        "mNN_k4": (
            both.to(torch.float64).sum(dim=(-2, -1)) / (qf.shape[-1] * k),
            torch.isfinite(qf).all(dim=(-2, -1)) & torch.isfinite(hf).all(dim=(-2, -1)),
        ),
        "CKNNA_code_k4": (cross / (denom + 1e-6), cknna_valid),
        "CKNNA_paper_eq16_k4": (
            torch.where(eq16_valid, (qc * hc * both).sum(dim=(-2, -1)) / eq16_den.clamp_min(1e-30), torch.nan),
            eq16_valid,
        ),
    }
    diagnostics = {
        "Q_boundary_tied_rows": q_ties,
        "H_boundary_tied_rows": h_ties,
        "CKNNA_cross": cross,
        "CKNNA_Q_self": aa,
        "CKNNA_H_self": bb,
        "CKNNA_denominator": denom,
    }
    return metrics, diagnostics


def mnn_count_mean(rows: list[dict[str, Any]], device: torch.device | str = "cuda") -> dict[str, Any]:
    """Exact rational mean of integer neighbor-intersection counts to preserve exact model ties."""
    denominators = [int(r["mNN_count_denominator"]) for r in rows]
    common = math.lcm(*denominators)
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    scaled = torch.tensor(
        [int(r["mNN_intersection_count"]) * (common // int(r["mNN_count_denominator"])) for r in rows],
        device=dev,
        dtype=torch.int64,
    )
    numerator = int(scaled.sum().item())
    denominator = common * len(rows)
    return {
        "value": numerator / denominator,
        "mNN_intersection_count": numerator,
        "mNN_count_denominator": denominator,
    }

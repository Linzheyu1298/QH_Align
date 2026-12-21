"""CUDA sensorimotor alignment (S^2): directed shared-neighbor unbiased HSIC + dual-arm EE DTW."""
from __future__ import annotations

from typing import Any

import torch


def _zero_diagonal(mat: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(mat.shape[-1], device=mat.device, dtype=torch.bool)
    return mat.masked_fill(eye, 0.0)


def cosine_gram(features: torch.Tensor) -> torch.Tensor:
    """Compute FP32 row-L2-normalized sensory cosine Gram matrix on GPU without TF32 drift."""
    if features.ndim != 2:
        raise ValueError(f"Expected sensory feature matrix [N, D], got {tuple(features.shape)}.")
    x = features.float()
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Nonfinite sensory features.")
    norms = x.norm(dim=-1, keepdim=True)
    if not bool((norms > 0).all()):
        raise ValueError("Zero-norm sensory feature encountered.")
    unit = x / norms.clamp_min(1e-12)
    if unit.is_cuda:
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return unit @ unit.T
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
    return unit @ unit.T


def hsic_unbiased_directed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC estimator preserving directed row/column structure (requires n > 3)."""
    n = int(a.shape[-1])
    if n <= 3 or a.shape[-2:] != b.shape[-2:]:
        raise ValueError("hsic_unbiased_directed requires equal square matrices with n > 3.")
    a0 = _zero_diagonal(a)
    b0 = _zero_diagonal(b)
    return (
        (a0 * b0.transpose(-1, -2)).sum(dim=(-2, -1))
        + a0.sum(dim=(-2, -1)) * b0.sum(dim=(-2, -1)) / ((n - 1) * (n - 2))
        - 2.0 * (a0.sum(dim=-2) * b0.sum(dim=-1)).sum(dim=-1) / (n - 2)
    ) / (n * (n - 3))


def dtw_symmetric2(costs: torch.Tensor) -> torch.Tensor:
    """Symmetric2 DTW dynamic program on GPU/CPU tensors of local step costs [..., H, W]."""
    h, w = int(costs.shape[-2]), int(costs.shape[-1])
    lead = costs.shape[:-2]
    grid = [[torch.full(lead, float("inf"), device=costs.device, dtype=costs.dtype) for _ in range(w)] for _ in range(h)]
    for i in range(h):
        for j in range(w):
            c = costs[..., i, j]
            if i == 0 and j == 0:
                val = c
            elif i == 0:
                val = grid[i][j - 1] + c
            elif j == 0:
                val = grid[i - 1][j] + c
            else:
                val = torch.minimum(
                    torch.minimum(grid[i - 1][j] + c, grid[i][j - 1] + c),
                    grid[i - 1][j - 1] + 2.0 * c,
                )
            grid[i][j] = val
    return grid[h - 1][w - 1]


def compute_ee_dtw(
    position: torch.Tensor,
    rotation: torch.Tensor,
    gripper: torch.Tensor,
    *,
    include_gripper: bool = True,
) -> torch.Tensor:
    """Pairwise symmetric2 DTW over recorded future dual-arm EE trajectories in FP64.

    Inputs:
        position: [N, h, arms, 3] in metres.
        rotation: [N, h, arms, 3, 3] SO(3) rotation matrices.
        gripper:  [N, h, arms] recorded gripper coordinates.
    Local cost per arm = ||dp||_2 + arccos((tr(R_a^T R_b) - 1)/2) + |dg|.
    """
    n, h, arms, d = position.shape
    if d != 3 or rotation.shape != (n, h, arms, 3, 3) or gripper.shape != (n, h, arms):
        raise ValueError("Recorded EE trajectory shapes disagree.")
    p = position.to(torch.float64)
    r = rotation.to(torch.float64)
    g = gripper.to(torch.float64)

    disp = (p[:, None, :, None] - p[None, :, None, :]).norm(dim=-1)
    inner = (r[:, None, :, None] * r[None, :, None, :]).sum(dim=(-2, -1))
    angle = ((inner - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    same_rot = (r[:, None, :, None] == r[None, :, None, :]).all(dim=-1).all(dim=-1)
    angle = angle.masked_fill(same_rot, 0.0)
    grip = (g[:, None, :, None] - g[None, :, None, :]).abs()

    local_cost = (disp + angle + (grip if include_gripper else 0.0)).sum(dim=-1)
    dist = dtw_symmetric2(local_cost)
    if not bool(torch.isfinite(dist).all()):
        raise ValueError("Nonfinite EE DTW distance matrix.")
    return dist


def compute_s2_score(
    sensory_gram: torch.Tensor,
    motor_distances: torch.Tensor,
    k: int = 10,
) -> dict[str, Any]:
    """Compute S^2 sensorimotor alignment (directed k-NN masked unbiased HSIC, floor 1e-10)."""
    k_mat = sensory_gram.to(torch.float64)
    d_mat = motor_distances.to(torch.float64)
    n = int(k_mat.shape[0])
    if k_mat.shape != (n, n) or d_mat.shape != (n, n) or not (1 <= k < n):
        raise ValueError("Paired sensory Gram and motor distance matrices require N > k and equal shape.")

    candidates = ~torch.eye(n, device=k_mat.device, dtype=torch.bool)
    s_vals = k_mat.masked_fill(~candidates, -torch.inf)
    m_vals = (-d_mat).masked_fill(~candidates, -torch.inf)

    _, s_idx = s_vals.topk(k, dim=-1, largest=True, sorted=True)
    _, m_idx = m_vals.topk(k, dim=-1, largest=True, sorted=True)
    mk = torch.zeros_like(k_mat).scatter_(-1, s_idx, 1.0)
    ml = torch.zeros_like(k_mat).scatter_(-1, m_idx, 1.0)
    inter = mk * ml

    num = hsic_unbiased_directed(inter * k_mat, inter)
    aa = hsic_unbiased_directed(mk * k_mat, mk * k_mat)
    bb = hsic_unbiased_directed(ml, ml)
    prod = aa * bb
    denom = prod.clamp_min(1e-10).sqrt()
    value = num / denom

    constant = bool(((k_mat - k_mat[0:1, :]).abs().amax() == 0).item())
    valid = bool(
        (aa > 0).item()
        and (bb > 0).item()
        and torch.isfinite(value).item()
        and not constant
        and torch.isfinite(d_mat).all().item()
    )
    return {
        "value": float(value.item()),
        "valid": valid,
        "numerator": float(num.item()),
        "sensory_self": float(aa.item()),
        "motor_self": float(bb.item()),
        "denominator": float(denom.item()),
        "floor_hit": bool((prod < 1e-10).item()),
        "mnn": float(inter.sum().item() / (n * k)),
        "N": n,
        "k": k,
        "metric": "S2_original_normalized_CKNNA",
    }

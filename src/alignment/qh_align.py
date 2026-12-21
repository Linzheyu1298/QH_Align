"""FP64 double-centered linear CKA and cyclic Latin-block QH Align scoring on CUDA."""
from __future__ import annotations

from typing import Any

import torch

from historical_settings import QH_LATIN_SEED as DEFAULT_LATIN_SEED
DEGENERACY_REL_TOL = 64.0 * torch.finfo(torch.float64).eps


def latin_indices(
    n: int = 16,
    seed: int = DEFAULT_LATIN_SEED,
    device: torch.device | str = "cuda",
    permutations: dict[str, list[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build fixed-observation (C) and cyclic mixed-observation (U) 16x16 block indices.

    Each mixed-observation block b pairs (o_{pi_O[(b + j) % n]}, q_{pi_Q[j]}) for j = 0..n-1,
    covering every cell of the n x n observation-by-noise grid exactly once across the n blocks.
    """
    dev = torch.device(device)
    if permutations is None:
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        pi_o = torch.randperm(n, generator=gen, device=dev)
        pi_q = torch.randperm(n, generator=gen, device=dev)
    else:
        pi_o = torch.tensor(permutations["pi_O"], device=dev, dtype=torch.long)
        pi_q = torch.tensor(permutations["pi_Q"], device=dev, dtype=torch.long)
        expected = torch.arange(n, device=dev, dtype=torch.long)
        if not (
            pi_o.shape == (n,)
            and pi_q.shape == (n,)
            and torch.equal(pi_o.sort().values, expected)
            and torch.equal(pi_q.sort().values, expected)
        ):
            raise ValueError("Explicit Latin permutations pi_O and pi_Q must permute 0..n-1.")

    j = torch.arange(n, device=dev, dtype=torch.long)
    conditional_idx = torch.arange(n * n, device=dev, dtype=torch.long).reshape(n, n)
    mixed_idx = torch.stack([pi_o[(b + j) % n] * n + pi_q for b in range(n)], dim=0)
    return conditional_idx, mixed_idx, pi_o, pi_q


def center_gram(gram: torch.Tensor) -> torch.Tensor:
    """Double-center the last two dimensions of a Gram matrix batch."""
    return (
        gram
        - gram.mean(dim=-1, keepdim=True)
        - gram.mean(dim=-2, keepdim=True)
        + gram.mean(dim=(-2, -1), keepdim=True)
    )


def linear_cka(
    k: torch.Tensor,
    l: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP64 double-centered linear CKA with 64*eps_64 degeneracy check.

    Returns (cka_score, analytic_permutation_bg, valid_mask, norm_k_centered, norm_l_centered).
    """
    kf = k.to(torch.float64)
    lf = l.to(torch.float64)
    tiny = torch.finfo(torch.float64).tiny

    scale_k = kf.square().sum(dim=(-2, -1)).sqrt()
    scale_l = lf.square().sum(dim=(-2, -1)).sqrt()

    kc = center_gram(kf)
    lc = center_gram(lf)
    norm_k = kc.square().sum(dim=(-2, -1)).sqrt()
    norm_l = lc.square().sum(dim=(-2, -1)).sqrt()

    tol = DEGENERACY_REL_TOL
    valid = (
        torch.isfinite(kc).all(dim=(-2, -1))
        & torch.isfinite(lc).all(dim=(-2, -1))
        & (norm_k > tol * scale_k.clamp_min(tiny))
        & (norm_l > tol * scale_l.clamp_min(tiny))
    )

    denom = (norm_k * norm_l).clamp_min(tiny)
    score = (kc * lc).sum(dim=(-2, -1)) / denom
    bg = (
        kc.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        * lc.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        / ((kc.shape[-1] - 1) * denom)
    )
    score = torch.where(valid, score, torch.nan)
    bg = torch.where(valid, bg, torch.nan)
    return score, bg, valid, norm_k, norm_l


def feature_grams(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Build row-L2-normalized cosine Gram and raw linear Gram matrices in FP64."""
    flat = x.reshape(x.shape[0], -1).to(torch.float64)
    norms = flat.norm(dim=-1)
    valid = bool(torch.isfinite(flat).all() and (norms > 0).all())
    raw = flat @ flat.T
    denom = (norms[:, None] * norms[None, :]).clamp_min(torch.finfo(torch.float64).tiny)
    cosine = raw / denom
    return cosine, raw, norms, valid


def score_grid(
    q_bank: torch.Tensor,
    h_grid: torch.Tensor,
    *,
    seed: int = DEFAULT_LATIN_SEED,
    latin_permutations: dict[str, list[int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Score a complete N x N paired (observation, noise) first-call representation grid.

    Args:
        q_bank: Native initial noise bank of shape [N, ...] (first 4 valid positions x scored channels).
        h_grid: Action-head input representations of shape [N, N, ...] matching (obs_i, noise_j).
        seed: Latin permutation seed (default 613002).
        latin_permutations: Optional frozen {'pi_O': [...], 'pi_Q': [...]} permutation dict.

    Returns:
        (block_rows, cell_kernels, anova_effects)
    """
    n = int(h_grid.shape[0])
    if int(h_grid.shape[1]) != n or int(q_bank.shape[0]) != n:
        raise ValueError(f"Expected square N x N paired grid; got Q={tuple(q_bank.shape)}, H={tuple(h_grid.shape)}")

    device = h_grid.device
    q_bank = q_bank.to(device)
    cond_idx, mixed_idx, pi_o, pi_q = latin_indices(n, seed=seed, device=device, permutations=latin_permutations)

    q_cos, q_raw, q_norms, q_valid = feature_grams(q_bank)
    h_cos, h_raw, h_norms, h_valid = feature_grams(h_grid.reshape(n * n, *h_grid.shape[2:]))

    tiny = torch.finfo(torch.float64).tiny
    rows: list[dict[str, Any]] = []
    for protocol, idx in (("conditional", cond_idx), ("mixed_observation", mixed_idx)):
        q_idx = idx % n
        for metric_name, q_gram, h_gram in (
            ("ordinary_full_CKA", q_cos, h_cos),
            ("raw_H_linear_CKA", q_raw, h_raw),
        ):
            q_blocks = q_gram[q_idx[:, :, None], q_idx[:, None, :]]
            h_blocks = h_gram[idx[:, :, None], idx[:, None, :]]
            score, bg, valid, norm_k, norm_l = linear_cka(q_blocks, h_blocks)
            valid = valid & bool(q_valid and h_valid)

            centered_h = center_gram(h_blocks.to(torch.float64))
            clean_h = torch.nan_to_num(centered_h, nan=0.0, posinf=0.0, neginf=0.0)
            eigen = torch.linalg.eigvalsh(clean_h).clamp_min(0.0)
            energy = eigen.square().sum(dim=-1)
            trace = eigen.sum(dim=-1)
            prob = eigen / trace[:, None].clamp_min(tiny)
            entropy_rank = (-(prob * prob.clamp_min(tiny).log()).sum(dim=-1)).exp()
            diag_sq = centered_h.diagonal(dim1=-2, dim2=-1).square().sum(dim=-1)

            for block_id in range(n):
                ok = bool(valid[block_id])
                val = float(score[block_id]) if ok else None
                rows.append(
                    {
                        "protocol": protocol,
                        "metric": metric_name,
                        "block_id": block_id,
                        "score": val,
                        "value": val,
                        "background": float(bg[block_id]) if ok else None,
                        "excess": float(score[block_id] - bg[block_id]) if ok else None,
                        "valid": ok,
                        "reason": None if ok else "nonfinite_or_degenerate_kernel_or_zero_feature",
                        "Q_centered_frobenius": float(norm_k[block_id]),
                        "H_centered_frobenius": float(norm_l[block_id]),
                        "H_off_diagonal_energy": float(energy[block_id] - diag_sq[block_id]),
                        "H_participation_rank": float(trace[block_id].square() / energy[block_id])
                        if float(energy[block_id]) > 0.0
                        else None,
                        "H_entropy_rank": float(entropy_rank[block_id]) if float(trace[block_id]) > 0.0 else None,
                        "H_largest_eigen_fraction": float(eigen[block_id, -1] / trace[block_id])
                        if float(trace[block_id]) > 0.0
                        else None,
                        "degeneracy_relative_tolerance": DEGENERACY_REL_TOL,
                        "N": n,
                        "block_count": n,
                    }
                )

    effects: list[dict[str, Any]] = []
    h_mat = h_grid.reshape(n, n, -1).to(torch.float64)
    h_unit = h_mat / h_mat.norm(dim=-1, keepdim=True).clamp_min(tiny)
    for definition, tensor in (("raw_H", h_mat), ("row_normalized_H", h_unit)):
        grand = tensor.mean(dim=(0, 1))
        obs_eff = tensor.mean(dim=1) - grand
        q_eff = tensor.mean(dim=0) - grand
        inter_eff = tensor - grand - obs_eff[:, None] - q_eff[None, :]
        obs_ss = float(obs_eff.square().sum() / n)
        q_ss = float(q_eff.square().sum() / n)
        inter_ss = float(inter_eff.square().sum() / (n * n))
        total_ss = obs_ss + q_ss + inter_ss
        effects.append(
            {
                "definition": definition,
                "observation_ss": obs_ss,
                "Q_ss": q_ss,
                "interaction_ss": inter_ss,
                "total_ss": total_ss,
                "observation_fraction": obs_ss / total_ss if total_ss > 0.0 else None,
                "Q_fraction": q_ss / total_ss if total_ss > 0.0 else None,
                "interaction_fraction": inter_ss / total_ss if total_ss > 0.0 else None,
            }
        )

    kernels = {
        "Q_cosine": q_cos.float().cpu(),
        "Q_raw": q_raw.float().cpu(),
        "H_cosine": h_cos.float().cpu(),
        "H_raw": h_raw.float().cpu(),
        "H_row_norms": h_norms.float().cpu(),
        "Q_row_norms": q_norms.float().cpu(),
        "pi_O": pi_o.cpu(),
        "pi_Q": pi_q.cpu(),
        "N": n,
    }
    return rows, kernels, effects


def reconstruct_resampled_scores(
    q_gram: torch.Tensor,
    h_gram: torch.Tensor,
    obs_indices: torch.Tensor,
    q_indices: torch.Tensor,
    pi_o: torch.Tensor,
    pi_q: torch.Tensor,
) -> torch.Tensor:
    """Recompute paired (conditional C, mixed-observation U) scores after O/Q resampling."""
    device = h_gram.device
    obs_indices = obs_indices.to(device)
    q_indices = q_indices.to(device)
    if obs_indices.ndim == 1:
        obs_indices = obs_indices[None]
        q_indices = q_indices[None]
    n = int(obs_indices.shape[-1])
    cells = (obs_indices[:, :, None] * n + q_indices[:, None, :]).reshape(-1, n, n)
    ar = torch.arange(n, device=device, dtype=torch.long)
    mixed = cells[:, pi_o[(ar[:, None] + ar[None, :]) % n], pi_q[None, :]]

    out = []
    for idx in (cells, mixed):
        k_sub = q_gram[..., idx[:, :, :, None], idx[:, :, None, :]]
        h_sub = h_gram[..., idx[:, :, :, None], idx[:, :, None, :]]
        block_scores = linear_cka(k_sub, h_sub)[0]
        out.append(block_scores.mean(dim=-1))
    return torch.stack(out, dim=-1)


def bootstrap_panel_uncertainty(
    q_grams: torch.Tensor,
    h_grams: torch.Tensor,
    pi_o: torch.Tensor,
    pi_q: torch.Tensor,
    draws: int = 200,
    seed: int = 613020,
) -> torch.Tensor:
    """Jointly resample observation and noise slots across all models on identical draws.

    Args:
        q_grams: [M, G, N*N, N*N] cell Q cosine Gram matrices.
        h_grams: [M, G, N*N, N*N] cell H cosine Gram matrices.
        pi_o, pi_q: [G, N] or [N] frozen Latin permutations.

    Returns:
        Tensor of shape [M, draws, 2] containing (C, U) bootstrap replicates.
    """
    if h_grams.ndim != 4:
        raise ValueError("Expected h_grams of shape [M, G, N*N, N*N].")
    device = h_grams.device
    n = round(h_grams.shape[-1] ** 0.5)
    panel_results = []
    for g in range(h_grams.shape[1]):
        gen = torch.Generator(device=device).manual_seed(int(seed + g))
        obs_idx = torch.randint(n, (draws, n), device=device, generator=gen)
        q_idx = torch.randint(n, (draws, n), device=device, generator=gen)
        po = pi_o[g] if pi_o.ndim == 2 else pi_o
        pq = pi_q[g] if pi_q.ndim == 2 else pi_q
        panel_results.append(reconstruct_resampled_scores(q_grams[:, g], h_grams[:, g], obs_idx, q_idx, po, pq))
    return torch.stack(panel_results, dim=1).mean(dim=1)

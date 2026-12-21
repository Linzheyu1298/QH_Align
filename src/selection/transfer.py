"""Cross-simulation transfer, incomplete external score completion, and rank fusion."""
from __future__ import annotations

from typing import Any

import torch

from .budget import shortlist_sets
from .ranking import rank_metrics, ranks, rbo_expected, topk_regret
from historical_settings import RBO_P


def evaluate_shared_base_disagreement(
    dojo_scores: dict[int, float],
    twin_clean: dict[int, float],
    twin_rand: dict[int, float],
    shared_ids: tuple[int, ...] = (1, 2, 4, 8, 10, 22, 34),
    device: torch.device | str = "cuda",
) -> list[dict[str, Any]]:
    """Compute 7-model Dojo <-> Twin ranking disagreement (Fig. 3(a), Supp. Tables S23-S24)."""
    directions = (
        ("Dojo", "Twin standard", dojo_scores, twin_clean),
        ("Twin standard", "Dojo", twin_clean, dojo_scores),
        ("Dojo", "Twin randomized", dojo_scores, twin_rand),
        ("Twin randomized", "Dojo", twin_rand, dojo_scores),
    )
    rows: list[dict[str, Any]] = []
    for src_name, tgt_name, src_map, tgt_map in directions:
        sx = torch.tensor([src_map[m] for m in shared_ids], device=device, dtype=torch.float64)
        ty = torch.tensor([tgt_map[m] for m in shared_ids], device=device, dtype=torch.float64)
        n = len(shared_ids)
        upper = torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1)
        dx = (sx[:, None] - sx[None, :])[upper]
        dy = (ty[:, None] - ty[None, :])[upper]
        comparable = (dx != 0) & (dy != 0)
        flips = int(((dx * dy) < 0)[comparable].sum().item())
        rows.append(
            {
                "source": src_name,
                "target": tgt_name,
                "model_count": n,
                "spearman_rho": float(rank_metrics(sx, ty)["spearman"].item()),
                "rbo_p05": float(rbo_expected(sx, ty, p=RBO_P).item()),
                "reversed_pairs": flips,
                "comparable_pairs": int(comparable.sum().item()),
                "top_pick_regret_pp": topk_regret(sx, ty, k=1)["regret_pp"],
            }
        )
    return rows


def evaluate_cross_sim_transfer(
    benchmark_pools: dict[str, dict[int, dict[str, float]]],
    directions: list[tuple[str, str]],
    device: torch.device | str = "cuda",
    *,
    shared_ids_by_direction: dict[tuple[str, str], tuple[int, ...]] | None = None,
    shortlist_k: int = 2,
    rbo_p: float = RBO_P,
) -> list[dict[str, Any]]:
    """Compare transferred source leaderboard vs target-observation U across Sim->Sim pairs.

    Defaults to intersecting supplied pools when shared_ids_by_direction is omitted.
    """
    rows: list[dict[str, Any]] = []
    for src_bench, tgt_bench in directions:
        src_pool = benchmark_pools[src_bench]
        tgt_pool = benchmark_pools[tgt_bench]
        if shared_ids_by_direction is None:
            common = sorted(set(src_pool) & set(tgt_pool))
            if len(common) < 3:
                continue
        else:
            common = list(shared_ids_by_direction[(src_bench, tgt_bench)])
            if len(common) < 3 or len(set(common)) != len(common) or not set(common) <= src_pool.keys() & tgt_pool.keys():
                raise ValueError(f"Invalid fixed transfer pool: {src_bench} -> {tgt_bench}.")
        lb_vec = torch.tensor([src_pool[m]["downstream"] for m in common], device=device, dtype=torch.float64)
        u_vec = torch.tensor([tgt_pool[m]["U"] for m in common], device=device, dtype=torch.float64)
        y_vec = torch.tensor([tgt_pool[m]["downstream"] for m in common], device=device, dtype=torch.float64)

        rows.append(
            {
                "source": src_bench,
                "target": tgt_bench,
                "shared_models": common,
                "n_shared": len(common),
                "lb_spearman": float(rank_metrics(lb_vec, y_vec)["spearman"].item()),
                "u_spearman": float(rank_metrics(u_vec, y_vec)["spearman"].item()),
                "lb_rbo": float(rbo_expected(lb_vec, y_vec, p=rbo_p).item()),
                "u_rbo": float(rbo_expected(u_vec, y_vec, p=rbo_p).item()),
                "lb_direct_regret_pp": topk_regret(lb_vec, y_vec, k=1)["regret_pp"],
                "u_direct_regret_pp": topk_regret(u_vec, y_vec, k=1)["regret_pp"],
                "lb_top2_excl_pp": topk_regret(lb_vec, y_vec, k=shortlist_k)["regret_pp"],
                "u_top2_excl_pp": topk_regret(u_vec, y_vec, k=shortlist_k)["regret_pp"],
            }
        )
    return rows


def compute_external_source_percentiles(
    target_model_ids: list[int],
    external_pools: dict[str, dict[str, dict[int, float]]],
    device: torch.device | str = "cuda",
) -> dict[str, torch.Tensor]:
    """Compute available-mean external percentile scores across fixed external simulation pools.

    Within each (benchmark, board), models are mapped to [0, 1] via average-rank percentile
    ranks(v) / (m - 1); conditions/boards within a benchmark are averaged first, then benchmarks.
    Uncovered models receive 0.5 placeholder in 'available' and are flagged False in 'covered'.
    """
    n_models = len(target_model_ids)
    sources = sorted(external_pools)
    matrix = torch.full((n_models, len(sources)), torch.nan, device=device, dtype=torch.float64)

    for s_idx, source in enumerate(sources):
        board_pcts: dict[int, list[float]] = {mid: [] for mid in target_model_ids}
        for _board, score_map in external_pools[source].items():
            shared = sorted(set(target_model_ids) & set(score_map))
            if not shared:
                continue
            vals = torch.tensor([score_map[m] for m in shared], device=device, dtype=torch.float64)
            pct = ranks(vals) / float(len(shared) - 1) if len(shared) > 1 else torch.full_like(vals, 0.5)
            for mid, pval in zip(shared, pct.tolist()):
                board_pcts[mid].append(pval)
        for m_idx, mid in enumerate(target_model_ids):
            if board_pcts[mid]:
                matrix[m_idx, s_idx] = float(
                    torch.tensor(board_pcts[mid], device=device, dtype=torch.float64).mean().item()
                )

    present = torch.isfinite(matrix)
    count = present.sum(dim=-1)
    available = torch.nan_to_num(matrix, nan=0.0).sum(dim=-1) / count.clamp_min(1)
    available = torch.where(count > 0, available, 0.5)
    filled = torch.nan_to_num(matrix, nan=0.5).mean(dim=-1)
    return {"available": available, "filled": filled, "covered": count > 0}


def evaluate_incomplete_external_dojo(
    mids: list[int],
    u_scores: dict[int, float],
    ext_scores: dict[int, float],
    task_matrix: torch.Tensor,
    fold_weights: torch.Tensor,
    fold_verify_idx: torch.Tensor,
    full_weights: torch.Tensor,
    masks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replay incomplete external score screening on Dojo 22-model, 561-fold strict success.

    Reproduces Main Table 5 and Supplement Table S10(b) across:
      - Random masking (16 frozen 6/22 masks, seed 20261117)
      - External top pick hidden (ID 16 removed, 16 random-fill repeats, seed 20261118)
      - OpenPI family hidden (IDs [1, 4, 14, 15] removed, 16 random-fill repeats, seed 20261118)
    """
    y = task_matrix.to(torch.float64)
    w = fold_weights.to(torch.float64)
    test = w @ y
    oracle = test.amax(dim=-1)
    verify_y = y[fold_verify_idx].mean(dim=1)
    full = full_weights.to(torch.float64) @ y
    full_oracle = full.max()
    mid_to_idx = {m: i for i, m in enumerate(mids)}

    methods = (
        "External only",
        "External + random fill",
        "External + uncovered U",
        "External + all-pool U",
        "Target U only",
    )
    u_order = sorted(mids, key=lambda m: (-u_scores[m], m))

    per_mask: list[dict[str, Any]] = []
    for mask in masks:
        covered = list(mask["covered"])
        ext_order = sorted(covered, key=lambda m: (-ext_scores[m], m))
        for method in methods:
            if method == "External only":
                pair = ext_order[:2]
            elif method == "External + random fill":
                pair = [ext_order[0], int(mask["random_fill"])]
            elif method == "External + uncovered U":
                pair = [ext_order[0], next(m for m in u_order if m not in covered)]
            elif method == "External + all-pool U":
                pair = [ext_order[0], next(m for m in u_order if m != ext_order[0])]
            elif method == "Target U only":
                pair = u_order[:2]
            else:
                raise ValueError(method)

            ix = [mid_to_idx[m] for m in pair]
            v = verify_y[:, ix]
            choice = torch.where(
                v[:, 0] > v[:, 1],
                test[:, ix[0]],
                torch.where(v[:, 1] > v[:, 0], test[:, ix[1]], test[:, ix].mean(dim=-1)),
            )
            r2 = oracle - choice
            excl = oracle - test[:, ix].amax(dim=-1)
            r1 = full_oracle - full[ix[0]]
            per_mask.append(
                {
                    "scenario": mask["kind"],
                    "mask_id": mask["mask_id"],
                    "method": method,
                    "covered_count": len(covered),
                    "shortlist": pair,
                    "R_1_0_pp": float(r1.item()),
                    "R_2_2_pp": float(r2.mean().item()),
                    "exclusion_loss_pp": float(excl.mean().item()),
                    "verification_loss_pp": float((r2 - excl).mean().item()),
                }
            )

    summary: list[dict[str, Any]] = []
    scenarios = list(dict.fromkeys(m["kind"] for m in masks))
    for scenario in scenarios:
        for method in methods:
            grp = [r for r in per_mask if r["scenario"] == scenario and r["method"] == method]
            r2_vals = [r["R_2_2_pp"] for r in grp]
            summary.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "masks": len(grp),
                    "covered_count": grp[0]["covered_count"],
                    "R_1_0_pp": sum(r["R_1_0_pp"] for r in grp) / len(grp),
                    "R_2_2_pp": sum(r2_vals) / len(r2_vals),
                    "exclusion_loss_pp": sum(r["exclusion_loss_pp"] for r in grp) / len(grp),
                    "verification_loss_pp": sum(r["verification_loss_pp"] for r in grp) / len(grp),
                    "R_2_2_min_pp": min(r2_vals),
                    "R_2_2_max_pp": max(r2_vals),
                }
            )
    return summary


def evaluate_shortlist_union_and_rank_fusion(
    dojo_mids: list[int],
    dojo_u: dict[int, float],
    dojo_ext: dict[int, float],
    authentic_ext_ids: list[int],
    coliseum_m_u: dict[int, float],
    coliseum_m_lb: dict[int, float],
    task_matrix: torch.Tensor,
    fold_weights: torch.Tensor,
    fold_verify_idx: torch.Tensor,
    common5_ids: tuple[int, ...] = (1, 4, 5, 10, 16),
) -> list[dict[str, Any]]:
    """Replay Dojo 22-pool union and Coliseum-M -> Dojo 5-candidate rank fusion (Table S11)."""
    y = task_matrix.to(torch.float64)
    w = fold_weights.to(torch.float64)
    test_all = w @ y
    verify_all = y[fold_verify_idx].mean(dim=1)
    mid_to_idx = {m: i for i, m in enumerate(dojo_mids)}

    def eval_pair(pool_ids: list[int], pair: list[int], pool_label: str, rule_label: str) -> dict[str, Any]:
        pool_ix = [mid_to_idx[m] for m in pool_ids]
        test_pool = test_all[:, pool_ix]
        oracle_pool = test_pool.amax(dim=-1)
        p_ix = [mid_to_idx[m] for m in pair]
        v = verify_all[:, p_ix]
        t_pair = test_all[:, p_ix]
        chosen = torch.where(
            v[:, 0] > v[:, 1],
            t_pair[:, 0],
            torch.where(v[:, 1] > v[:, 0], t_pair[:, 1], t_pair.mean(dim=-1)),
        )
        regret = oracle_pool - chosen
        excl = oracle_pool - t_pair.amax(dim=-1)
        return {
            "pool": pool_label,
            "rule": rule_label,
            "shortlist": pair,
            "R_2_2_pp": float(regret.mean().item()),
            "exclusion_loss_pp": float(excl.mean().item()),
            "verification_loss_pp": float((regret - excl).mean().item()),
        }

    ext_order = sorted(authentic_ext_ids, key=lambda m: (-dojo_ext[m], m))
    u_order = sorted(dojo_mids, key=lambda m: (-dojo_u[m], m))
    rows = [
        eval_pair(dojo_mids, ext_order[:2], "Dojo (22)", "External top two"),
        eval_pair(
            dojo_mids,
            [ext_order[0], next(m for m in u_order if m != ext_order[0])],
            "Dojo (22)",
            "External top pick + target U",
        ),
        eval_pair(dojo_mids, u_order[:2], "Dojo (22)", "Target U top two"),
    ]

    c5 = list(common5_ids)
    src_lb_order = sorted(c5, key=lambda m: (-coliseum_m_lb[m], m))
    src_u_order = sorted(c5, key=lambda m: (-coliseum_m_u[m], m))
    tgt_u_order = sorted(c5, key=lambda m: (-dojo_u[m], m))
    fused_order = sorted(c5, key=lambda m: ((src_u_order.index(m) + 1) + (tgt_u_order.index(m) + 1), m))
    rows.extend(
        [
            eval_pair(c5, src_lb_order[:2], "Coliseum-M -> Dojo (5)", "Source top two"),
            eval_pair(
                c5,
                [src_lb_order[0], next(m for m in tgt_u_order if m != src_lb_order[0])],
                "Coliseum-M -> Dojo (5)",
                "Source top pick + target U",
            ),
            eval_pair(c5, tgt_u_order[:2], "Coliseum-M -> Dojo (5)", "Target U top two"),
            eval_pair(
                c5,
                fused_order[:2],
                "Coliseum-M -> Dojo (5)",
                "Equal-weight fusion of source and target U ranks",
            ),
        ]
    )
    return rows

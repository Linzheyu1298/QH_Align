"""Budgeted shortlist selection, verification folds, subpool analysis, and specialist retention."""
from __future__ import annotations

import itertools
import math
from typing import Any

import torch

from .ranking import lcs_lengths, rank_metrics, rbo_expected, strict_orders
from historical_settings import RBO_P, FIXED_BUDGET_SEED, BUDGET_SWEEP_SEED


def shortlist_sets(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Enumerate all exact top-k index subsets accounting for boundary score ties."""
    xf = scores.to(torch.float64)
    boundary = xf.sort(descending=True).values[k - 1]
    fixed = torch.where(xf > boundary)[0].tolist()
    tied = torch.where(xf == boundary)[0].tolist()
    combos = [fixed + list(c) for c in itertools.combinations(tied, k - len(fixed))]
    return torch.tensor(combos, device=xf.device, dtype=torch.long)


def selection_probabilities(
    scores: torch.Tensor,
    k: int,
    verification: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact selection probabilities after top-k shortlisting and optional verification."""
    xf = scores.to(torch.float64)
    sets = shortlist_sets(xf, k)
    if verification is None:
        if k != 1:
            raise ValueError("Direct selection without verification requires k=1.")
        prob = torch.zeros(len(xf), device=xf.device, dtype=torch.float64)
        prob.scatter_add_(
            0,
            sets.flatten(),
            torch.full((sets.numel(),), 1.0 / sets.numel(), device=xf.device, dtype=torch.float64),
        )
        return prob

    ver = verification.to(torch.float64)
    selected = ver[:, sets]
    best = selected.amax(dim=-1, keepdim=True)
    weights = (selected == best).to(torch.float64)
    weights = weights / (weights.sum(dim=-1, keepdim=True) * len(sets))
    prob = torch.zeros((len(ver), len(xf)), device=xf.device, dtype=torch.float64)
    prob.scatter_add_(1, sets.flatten()[None].expand(len(ver), -1), weights.flatten(1))
    return prob


def random_budget_probabilities(verification: torch.Tensor, k: int) -> torch.Tensor:
    """Exact hypergeometric selection probabilities for a uniform random top-k shortlist."""
    ver = verification.to(torch.float64)
    m = int(ver.shape[-1])
    greater = (ver[..., None, :] > ver[..., :, None]).sum(dim=-1)
    equal = (ver[..., None, :] == ver[..., :, None]).sum(dim=-1)
    choose = torch.tensor(
        [math.comb(i, k) if i >= k else 0 for i in range(m + 1)],
        device=ver.device,
        dtype=torch.float64,
    )
    return (choose[m - greater] - choose[m - greater - equal]) / math.comb(m, k) / equal


def top_two_exclusion(scores: torch.Tensor, evaluation: torch.Tensor) -> torch.Tensor:
    """Top-two shortlist exclusion loss per fold: oracle - E[max_{m in top-2} eval(m)]."""
    sets = shortlist_sets(scores, 2)
    return evaluation.amax(dim=-1) - evaluation[:, sets].amax(dim=-1).mean(dim=-1)


def fixed_model_scores(model_ids: list[int], anchor_id: int = 1, device: torch.device | str = "cuda") -> torch.Tensor:
    """Fixed-anchor baseline (prioritizes pi0.5 ID 1; uniform over remaining candidates for L >= 2)."""
    return torch.tensor(
        [1.0 if int(mid) == int(anchor_id) else 0.0 for mid in model_ids],
        device=device,
        dtype=torch.float64,
    )


def dojo_category_fold_weights(
    tasks: list[str],
    categories: dict[str, str],
    pairs: torch.Tensor,
) -> torch.Tensor:
    """Build 4-category equal-weight held-out test weights on RoboDojo 2-task folds (561 folds)."""
    device = pairs.device
    n_tasks = len(tasks)
    n_folds = int(len(pairs))
    mask = torch.ones((n_folds, n_tasks), device=device, dtype=torch.bool)
    mask.scatter_(1, pairs, False)
    unique_cats = sorted(set(categories.values()))
    weights = torch.zeros((n_folds, n_tasks), device=device, dtype=torch.float64)
    for cat in unique_cats:
        in_cat = torch.tensor([categories[t] == cat for t in tasks], device=device, dtype=torch.bool)
        kept = (mask & in_cat[None, :]).to(torch.float64)
        weights += kept / kept.sum(dim=-1, keepdim=True) / len(unique_cats)
    return weights


def uniform_fold_weights(n_tasks: int, pairs: torch.Tensor) -> torch.Tensor:
    """Build uniform held-out test weights across remaining n_tasks - 2 tasks (1,225 Twin folds)."""
    device = pairs.device
    n_folds = int(len(pairs))
    mask = torch.ones((n_folds, n_tasks), device=device, dtype=torch.bool)
    mask.scatter_(1, pairs, False)
    return mask.to(torch.float64) / float(n_tasks - 2)


def evaluate_budget_table(
    task_matrix: torch.Tensor,
    pairs: torch.Tensor,
    weights: torch.Tensor,
    score_vectors: dict[str, torch.Tensor | None],
    budgets: tuple[tuple[int, int], ...] = ((1, 0), (2, 1), (2, 2)),
) -> list[dict[str, Any]]:
    """Evaluate R(L, T), shortlist exclusion loss, and verification error on shared pre-reserved folds.

    Matches Table 3(a) exact protocol:
      - T=0 (L=1): direct selection on held-out test weights.
      - T=1 (L=2): averages single-task verification Y[pairs[:,0]] and Y[pairs[:,1]] on identical held-out weights.
      - T=2 (L=2): 2-task mean verification Y[pairs].mean(1) on identical held-out weights.
      - Passing None as the score vector evaluates the exact hypergeometric uniform-random baseline.
    """
    y = task_matrix.to(torch.float64)
    w = weights.to(torch.float64)
    evaluation = w @ y
    oracle = evaluation.amax(dim=-1)
    n_folds, n_models = evaluation.shape

    rows: list[dict[str, Any]] = []
    for method, score in score_vectors.items():
        is_random = score is None
        for shortlist_k, ver_tasks in budgets:
            if ver_tasks == 0:
                if is_random:
                    prob = torch.full((n_folds, n_models), 1.0 / n_models, device=y.device, dtype=torch.float64)
                    excl = oracle - evaluation.mean(dim=-1)
                else:
                    p1 = selection_probabilities(score, shortlist_k)
                    prob = p1[None, :].expand(n_folds, -1)
                    excl = oracle - (prob * evaluation).sum(dim=-1)
                regret = oracle - (prob * evaluation).sum(dim=-1)
            else:
                ver_list = [y[pairs].mean(dim=1)] if ver_tasks == 2 else [y[pairs[:, 0]], y[pairs[:, 1]]]
                probs = []
                for ver in ver_list:
                    if is_random:
                        probs.append(random_budget_probabilities(ver, shortlist_k))
                    else:
                        probs.append(selection_probabilities(score, shortlist_k, ver))
                prob = torch.stack(probs, dim=0).mean(dim=0)
                regret = oracle - (prob * evaluation).sum(dim=-1)
                if is_random:
                    p_oracle_k = random_budget_probabilities(evaluation, shortlist_k)
                    excl = oracle - (p_oracle_k * evaluation).sum(dim=-1)
                else:
                    sets = shortlist_sets(score, shortlist_k)
                    excl = oracle - evaluation[:, sets].amax(dim=-1).mean(dim=-1)

            ver_err = regret - excl
            rows.append(
                {
                    "method": method,
                    "budget": f"R({shortlist_k},{ver_tasks})",
                    "L": shortlist_k,
                    "T": ver_tasks,
                    "regret_pp": float(regret.mean().item()),
                    "exclusion_loss_pp": float(excl.mean().item()),
                    "verification_error_pp": float(ver_err.mean().item()),
                    "fold_count": n_folds,
                    "model_count": n_models,
                }
            )
    return rows


def subpool_metric_correlations(
    u_scores: torch.Tensor,
    abilities: torch.Tensor,
    subpool_size: int,
    batch_size: int = 8192,
) -> dict[str, Any]:
    """Enumerate all C(N, subpool_size) subsets on CUDA and correlate ranking metrics with -exclusion loss.

    Reproduces Supplement Table S3 (Dojo 20c10=184,756, Twin 16c8=12,870, Casa365 12c6=924).
    """
    device = u_scores.device
    u = u_scores.to(torch.float64)
    y = abilities.to(torch.float64)
    n = int(u.numel())
    all_combos = list(itertools.combinations(range(n), subpool_size))
    total = len(all_combos)

    spearman_all = torch.empty(total, device=device, dtype=torch.float64)
    neg_mmrv_all = torch.empty(total, device=device, dtype=torch.float64)
    lcs_all = torch.empty(total, device=device, dtype=torch.float64)
    rbo_all = torch.empty(total, device=device, dtype=torch.float64)
    neg_excl_all = torch.empty(total, device=device, dtype=torch.float64)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        idx = torch.tensor(all_combos[start:end], device=device, dtype=torch.long)
        sub_u = u[idx]
        sub_y = y[idx]

        rm = rank_metrics(sub_u, sub_y)
        spearman_all[start:end] = rm["spearman"]
        neg_mmrv_all[start:end] = -rm["mmrv"]
        rbo_all[start:end] = rbo_expected(sub_u, sub_y, p=RBO_P)

        pred_order = sub_u.argsort(dim=-1, descending=True, stable=True)
        true_order = sub_y.argsort(dim=-1, descending=True, stable=True)
        lcs_all[start:end] = lcs_lengths(pred_order, true_order).to(torch.float64) / float(subpool_size)

        top2_idx = pred_order[:, :2]
        top2_best = sub_y.gather(1, top2_idx).amax(dim=-1)
        neg_excl_all[start:end] = -(sub_y.amax(dim=-1) - top2_best)

    return {
        "n_models": n,
        "subpool_size": subpool_size,
        "subpool_count": total,
        "spearman_vs_neg_excl": float(rank_metrics(spearman_all, neg_excl_all)["spearman"].item()),
        "neg_mmrv_vs_neg_excl": float(rank_metrics(neg_mmrv_all, neg_excl_all)["spearman"].item()),
        "lcs_vs_neg_excl": float(rank_metrics(lcs_all, neg_excl_all)["spearman"].item()),
        "rbo_vs_neg_excl": float(rank_metrics(rbo_all, neg_excl_all)["spearman"].item()),
    }


def fixed_verification_budget_replay(
    task_matrix: torch.Tensor,
    u_scores: torch.Tensor,
    c_scores: torch.Tensor,
    family_ids: list[str],
    budget_b: int = 30,
    configs: tuple[tuple[str, int, int], ...] = (("A", 3, 10), ("B", 5, 6), ("C", 10, 3)),
    n_splits: int = 8192,
    seed: int = FIXED_BUDGET_SEED,
) -> list[dict[str, Any]]:
    """Fixed total verification budget B = K * v replay on archived 20-model 42-task Dojo (Table S5)."""
    y = task_matrix.to(torch.float64)
    device = y.device
    n_tasks, n_models = y.shape
    gen = torch.Generator(device=device).manual_seed(int(seed))

    rows: list[dict[str, Any]] = []
    for label, k, v in configs:
        if k * v != budget_b:
            raise ValueError(f"Expected K*v == {budget_b}, got {k}*{v}.")
        rand_keys = torch.rand((n_splits, n_tasks), device=device, generator=gen, dtype=torch.float64)
        perm = rand_keys.argsort(dim=-1)
        ver_idx = perm[:, :v]
        test_idx = perm[:, v:]
        ver_scores = y[ver_idx].mean(dim=1)
        test_scores = y[test_idx].mean(dim=1)
        oracle = test_scores.amax(dim=-1)

        for rule_name, score_vec in (("U", u_scores), ("C", c_scores)):
            sets = shortlist_sets(score_vec, k)
            prob = selection_probabilities(score_vec, k, ver_scores)
            regret = oracle - (prob * test_scores).sum(dim=-1)
            excl = oracle - test_scores[:, sets].amax(dim=-1).mean(dim=-1)
            rows.append(
                {
                    "setup": label,
                    "K": k,
                    "v": v,
                    "B": budget_b,
                    "rule": rule_name,
                    "exclusion_loss_pp": float(excl.mean().item()),
                    "verification_loss_pp": float((regret - excl).mean().item()),
                    "final_regret_pp": float(regret.mean().item()),
                    "splits": n_splits,
                }
            )

        if label == "B":
            p_rand = random_budget_probabilities(ver_scores, k)
            reg_rand = oracle - (p_rand * test_scores).sum(dim=-1)
            p_orac = random_budget_probabilities(test_scores, k)
            excl_rand = oracle - (p_orac * test_scores).sum(dim=-1)
            rows.append(
                {
                    "setup": label,
                    "K": k,
                    "v": v,
                    "B": budget_b,
                    "rule": "Uniform random",
                    "exclusion_loss_pp": float(excl_rand.mean().item()),
                    "verification_loss_pp": float((reg_rand - excl_rand).mean().item()),
                    "final_regret_pp": float(reg_rand.mean().item()),
                    "splits": n_splits,
                }
            )
            # Random distinct families baseline
            fam_to_members: dict[str, list[int]] = {}
            for m_idx, fam in enumerate(family_ids):
                fam_to_members.setdefault(fam, []).append(m_idx)
            fam_list = sorted(fam_to_members)
            reg_fam = torch.empty(n_splits, device=device, dtype=torch.float64)
            excl_fam = torch.empty(n_splits, device=device, dtype=torch.float64)
            for s in range(n_splits):
                chosen_fams = torch.randperm(len(fam_list), generator=gen, device=device)[:k].tolist()
                chosen = []
                for f_idx in chosen_fams:
                    members = fam_to_members[fam_list[f_idx]]
                    pick = int(torch.randint(len(members), (1,), generator=gen, device=device).item())
                    chosen.append(members[pick])
                idx_t = torch.tensor(chosen, device=device, dtype=torch.long)
                v_sub = ver_scores[s, idx_t]
                t_sub = test_scores[s, idx_t]
                winners = v_sub == v_sub.amax()
                chosen_val = t_sub[winners].mean()
                reg_fam[s] = oracle[s] - chosen_val
                excl_fam[s] = oracle[s] - t_sub.amax()
            rows.append(
                {
                    "setup": label,
                    "K": k,
                    "v": v,
                    "B": budget_b,
                    "rule": "Random distinct families",
                    "exclusion_loss_pp": float(excl_fam.mean().item()),
                    "verification_loss_pp": float((reg_fam - excl_fam).mean().item()),
                    "final_regret_pp": float(reg_fam.mean().item()),
                    "splits": n_splits,
                }
            )
    return rows


def minimum_budget_sweep(
    task_matrix: torch.Tensor,
    u_scores: torch.Tensor,
    targets_pp: tuple[float, ...] = (4.5, 5.0),
    k_grid: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20),
    v_grid: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20),
    n_splits: int = 2048,
    seed: int = BUDGET_SWEEP_SEED,
) -> list[dict[str, Any]]:
    """Find minimum total model-task budget B = K * v reaching each regret threshold (Table S6)."""
    y = task_matrix.to(torch.float64)
    device = y.device
    n_tasks, n_models = y.shape
    gen = torch.Generator(device=device).manual_seed(int(seed))

    results: list[dict[str, Any]] = []
    for k in k_grid:
        if k > n_models:
            continue
        for v in v_grid:
            if v >= n_tasks:
                continue
            rand_keys = torch.rand((n_splits, n_tasks), device=device, generator=gen, dtype=torch.float64)
            perm = rand_keys.argsort(dim=-1)
            ver = y[perm[:, :v]].mean(dim=1)
            test = y[perm[:, v:]].mean(dim=1)
            oracle = test.amax(dim=-1)

            p_u = selection_probabilities(u_scores, k, ver)
            reg_u = float((oracle - (p_u * test).sum(dim=-1)).mean().item())
            p_r = random_budget_probabilities(ver, k)
            reg_r = float((oracle - (p_r * test).sum(dim=-1)).mean().item())
            results.append({"K": k, "v": v, "B": k * v, "regret_U_pp": reg_u, "regret_random_pp": reg_r})

    summary = []
    for idx_t, target in enumerate(targets_pp):
        u_hits = [r["B"] for r in results if r["regret_U_pp"] <= target]
        r_hits = [r["B"] for r in results if r["regret_random_pp"] <= target]
        summary.append(
            {
                "target_label": chr(ord("A") + idx_t),
                "regret_target_pp": target,
                "min_budget_U": min(u_hits) if u_hits else None,
                "min_budget_random": min(r_hits) if r_hits else None,
            }
        )
    return summary


def specialist_category_retention(
    task_matrix: torch.Tensor,
    task_categories: list[str],
    u_scores: torch.Tensor,
    c_scores: torch.Tensor,
    shortlist_sizes: tuple[int, ...] = (1, 2, 3, 5),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute specialist category gaps & per-task exclusion across shortlist sizes (Tables S7-S8)."""
    y = task_matrix.to(torch.float64)
    device = y.device
    unique_cats = sorted(set(task_categories))
    cat_means = torch.stack(
        [
            y[torch.tensor([c == cat for c in task_categories], device=device, dtype=torch.bool)].mean(dim=0)
            for cat in unique_cats
        ],
        dim=0,
    )

    size_rows: list[dict[str, Any]] = []
    for idx_s, k in enumerate(shortlist_sizes):
        u_sets = shortlist_sets(u_scores, k)
        c_sets = shortlist_sets(c_scores, k)
        u_cat_gap = (cat_means.amax(dim=-1) - cat_means[:, u_sets].amax(dim=-1).mean(dim=-1)).amax().item()
        c_cat_gap = (cat_means.amax(dim=-1) - cat_means[:, c_sets].amax(dim=-1).mean(dim=-1)).amax().item()
        u_task_excl = (y.amax(dim=-1) - y[:, u_sets].amax(dim=-1).mean(dim=-1)).mean().item()
        c_task_excl = (y.amax(dim=-1) - y[:, c_sets].amax(dim=-1).mean(dim=-1)).mean().item()
        p_rand = random_budget_probabilities(y, k)
        rand_task_excl = (y.amax(dim=-1) - (p_rand * y).sum(dim=-1)).mean().item()
        size_rows.append(
            {
                "size_level": chr(ord("A") + idx_s),
                "K": k,
                "max_category_gap_U_pp": float(u_cat_gap),
                "max_category_gap_C_pp": float(c_cat_gap),
                "task_exclusion_U_pp": float(u_task_excl),
                "task_exclusion_C_pp": float(c_task_excl),
                "task_exclusion_random_pp": float(rand_task_excl),
            }
        )

    # Category-level gap at K=3 comparing other-category history vs U vs C (Table S8)
    cat_rows: list[dict[str, Any]] = []
    u3 = shortlist_sets(u_scores, 3)
    c3 = shortlist_sets(c_scores, 3)
    for ci, cat in enumerate(unique_cats):
        other_mask = torch.tensor([c != cat for c in task_categories], device=device, dtype=torch.bool)
        other_history = y[other_mask].mean(dim=0)
        h3 = shortlist_sets(other_history, 3)
        target_vec = cat_means[ci]
        best = float(target_vec.max().item())
        cat_rows.append(
            {
                "target_category": cat,
                "other_category_history_gap_pp": best - float(target_vec[h3].amax(dim=-1).mean().item()),
                "mixed_U_gap_pp": best - float(target_vec[u3].amax(dim=-1).mean().item()),
                "fixed_C_gap_pp": best - float(target_vec[c3].amax(dim=-1).mean().item()),
            }
        )
    return size_rows, cat_rows

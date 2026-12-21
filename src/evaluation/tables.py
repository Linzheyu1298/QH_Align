"""Replay simulation tables from prepared score and task inputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from benchmarks.manifests import (
    input_file_identity,
    load_config_json,
    load_dojo_budget_data,
    load_frozen_masks,
    load_frozen_tables,
    load_twin_4model_task_matrices,
    load_twin_6model_task_matrices,
)
from paths import OUTPUT_ROOT, default_device, resolve_benchmark_data, resolve_config
from historical_settings import (FUSION_COL_M_IDS, RBO_P, STRESS_FILL_SEED, STRESS_REPEATS, TABLE3_BUDGETS,
    TABLE4A_DIRECTIONS, TWIN_BUDGET_IDS, TWIN_COVERAGE_IDS, TWIN_TASKS,
    paper_settings, table4a_score_inputs)
from selection.budget import (
    evaluate_budget_table,
    fixed_model_scores,
    subpool_metric_correlations,
    uniform_fold_weights,
)
from selection.ranking import random_rank_reference, rank_metrics, ranking_summary, rbo_expected, topk_regret
from selection.transfer import (
    compute_external_source_percentiles,
    evaluate_cross_sim_transfer,
    evaluate_incomplete_external_dojo,
    evaluate_shared_base_disagreement,
    evaluate_shortlist_union_and_rank_fusion,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _compute_table1_sim_rankings(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Reproduce Main Paper Table 1 (Simulation ranking evaluation) + benchmark macro-average."""
    settings = [
        ("Dojo", "All tasks", "Dojo", "downstream_score"),
        ("Twin", "Clean", "Twin", "downstream_score"),
        ("Twin", "Randomized", "Twin", "twin_randomized"),
        ("Coliseum", "Instruction", "Coliseum I", "downstream_score"),
        ("Coliseum", "Manipulation", "Coliseum M", "downstream_score"),
        ("Coliseum", "Spatial", "Coliseum S", "downstream_score"),
        ("Coliseum", "Robustness", "Coliseum R", "downstream_score"),
        ("Casa365", "-", "Casa365", "downstream_score"),
    ]
    by_pool: dict[str, list[dict[str, Any]]] = {}
    for rec in frozen["candidate_scores_69"]:
        by_pool.setdefault(rec["setting"], []).append(rec)

    rows: list[dict[str, Any]] = []
    for bench_label, cond_label, pool_key, target_field in settings:
        pool = by_pool[pool_key]
        u = torch.tensor([r["U_0pct"] for r in pool], device=device, dtype=torch.float64)
        s2 = torch.tensor([r["S2"] for r in pool], device=device, dtype=torch.float64)
        y = torch.tensor([r[target_field] for r in pool], device=device, dtype=torch.float64)

        u_stat = ranking_summary(u, y, p=RBO_P)
        s2_stat = ranking_summary(s2, y, p=RBO_P)
        rand_stat = random_rank_reference(y, p=RBO_P)
        rows.append(
            {
                "benchmark": bench_label,
                "setting": cond_label,
                "n_models": len(pool),
                "s2_rho": s2_stat["spearman_rho"],
                "u_rho": u_stat["spearman_rho"],
                "s2_rbo": s2_stat["rbo_p05"],
                "rand_rbo": rand_stat["rbo_p05"],
                "u_rbo": u_stat["rbo_p05"],
                "s2_direct_R_pp": s2_stat["direct_regret_pp"],
                "rand_direct_R_pp": rand_stat["direct_regret_pp"],
                "u_direct_R_pp": u_stat["direct_regret_pp"],
                "s2_top2_excl_pp": s2_stat["top_two_exclusion_pp"],
                "rand_top2_excl_pp": rand_stat["top_two_exclusion_pp"],
                "u_top2_excl_pp": u_stat["top_two_exclusion_pp"],
            }
        )

    # Benchmark macro-average: average conditions within each benchmark first, then across 4 benchmarks.
    metric_keys = [
        "s2_rho",
        "u_rho",
        "s2_rbo",
        "rand_rbo",
        "u_rbo",
        "s2_direct_R_pp",
        "rand_direct_R_pp",
        "u_direct_R_pp",
        "s2_top2_excl_pp",
        "rand_top2_excl_pp",
        "u_top2_excl_pp",
    ]
    overall: dict[str, Any] = {"benchmark": "Overall", "setting": "-", "n_models": 69}
    bench_groups = ["Dojo", "Twin", "Coliseum", "Casa365"]
    for key in metric_keys:
        per_bench = []
        for bname in bench_groups:
            vals = torch.tensor(
                [r[key] for r in rows if r["benchmark"] == bname], device=device, dtype=torch.float64
            )
            per_bench.append(float(vals.mean().item()))
        overall[key] = float(torch.tensor(per_bench, device=device, dtype=torch.float64).mean().item())
    rows.append(overall)
    return rows


def _compute_table3a_budget(frozen: dict[str, Any], device: torch.device) -> dict[str, list[dict[str, Any]]]:
    """Reproduce Main Paper Table 3(a): Budgeted model selection on Dojo (22) and Twin (6)."""
    dojo = load_dojo_budget_data(device=device)
    dojo_mids = dojo["model_ids"]
    dojo_scores = {
        "S2": torch.tensor([dojo["s2_map"][m] for m in dojo_mids], device=device, dtype=torch.float64),
        "Ext.": torch.tensor([dojo["ext_available_map"][m] for m in dojo_mids], device=device, dtype=torch.float64),
        "Fixed": fixed_model_scores(dojo_mids, anchor_id=1, device=device),
        "Rand.": None,
        "U": torch.tensor([dojo["u_map"][m] for m in dojo_mids], device=device, dtype=torch.float64),
    }
    dojo_rows = evaluate_budget_table(
        dojo["task_matrix"],
        dojo["fold_verify_idx"],
        dojo["fold_weights"],
        dojo_scores,
        budgets=TABLE3_BUDGETS,
    )

    twin6 = load_twin_6model_task_matrices(device=device)
    t_mids = twin6["model_ids"]
    if tuple(t_mids) != TWIN_BUDGET_IDS:
        raise ValueError("Bundled Twin verification candidates do not match frozen Table 3(a) settings.")
    pairs_50 = torch.combinations(torch.arange(TWIN_TASKS, device=device, dtype=torch.long), r=2)
    weights_50 = uniform_fold_weights(TWIN_TASKS, pairs_50)

    twin_pool = {int(r["model_id"]): r for r in frozen["candidate_scores_69"] if r["setting"] == "Twin"}
    ext_pools: dict[str, dict[str, dict[int, float]]] = {"Dojo": {"all": {}}, "Casa365": {"all": {}}, "Coliseum": {}}
    for rec in frozen["candidate_scores_69"]:
        mid = int(rec["model_id"])
        if rec["setting"] == "Dojo":
            ext_pools["Dojo"]["all"][mid] = float(rec["downstream_score"])
        elif rec["setting"] == "Casa365":
            ext_pools["Casa365"]["all"][mid] = float(rec["downstream_score"])
        elif rec["setting"].startswith("Coliseum "):
            ext_pools["Coliseum"].setdefault(rec["setting"], {})[mid] = float(rec["downstream_score"])

    twin_ext = compute_external_source_percentiles(t_mids, ext_pools, device=device)["available"]
    twin_u = torch.tensor([twin_pool[m]["U_0pct"] for m in t_mids], device=device, dtype=torch.float64)
    twin_s2 = torch.tensor([twin_pool[m]["S2"] for m in t_mids], device=device, dtype=torch.float64)
    twin_fixed = fixed_model_scores(t_mids, anchor_id=1, device=device)
    twin_clean_rank = twin6["matrices"]["clean"].mean(dim=0)

    twin_clean_rows = evaluate_budget_table(
        twin6["matrices"]["clean"],
        pairs_50,
        weights_50,
        {"S2": twin_s2, "Ext.": twin_ext, "Fixed": twin_fixed, "Rand.": None, "U": twin_u},
        budgets=TABLE3_BUDGETS,
    )
    twin_rand_rows = evaluate_budget_table(
        twin6["matrices"]["randomized"],
        pairs_50,
        weights_50,
        {
            "S2": twin_s2,
            "Ext.": twin_ext,
            "Fixed": twin_fixed,
            "Rand.": None,
            "U": twin_u,
            "Clean rank": twin_clean_rank,
        },
        budgets=TABLE3_BUDGETS,
    )
    return {"Dojo": dojo_rows, "Twin_clean": twin_clean_rows, "Twin_randomized": twin_rand_rows}


def _compute_table4a_and_s9_transfer(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Compare model rankings on active-pool intersections."""
    pools: dict[str, dict[int, dict[str, float]]] = {}
    for rec in frozen["candidate_scores_69"]:
        pools.setdefault(rec["setting"], {})[int(rec["model_id"])] = {
            "U": float(rec["U_0pct"]),
            "downstream": float(rec["downstream_score"]),
        }
    directions_20 = [
        ("Dojo", "Twin"),
        ("Dojo", "Casa365"),
        ("Dojo", "Coliseum I"),
        ("Dojo", "Coliseum M"),
        ("Dojo", "Coliseum S"),
        ("Twin", "Dojo"),
        ("Twin", "Casa365"),
        ("Twin", "Coliseum I"),
        ("Twin", "Coliseum M"),
        ("Twin", "Coliseum S"),
        ("Casa365", "Dojo"),
        ("Casa365", "Twin"),
        ("Casa365", "Coliseum I"),
        ("Coliseum I", "Dojo"),
        ("Coliseum I", "Twin"),
        ("Coliseum I", "Casa365"),
        ("Coliseum M", "Dojo"),
        ("Coliseum M", "Twin"),
        ("Coliseum S", "Dojo"),
        ("Coliseum S", "Twin"),
    ]
    return evaluate_cross_sim_transfer(pools, directions_20, device=device)


def _compute_main_table4a_archived(device: torch.device) -> list[dict[str, Any]]:
    """Compute the four Table 4(a) directions from the bundled score inputs."""
    settings = paper_settings("table4a", require_complete=True)["table4a"]
    pools, directions = table4a_score_inputs()
    ids = {(source, target):settings["direction_member_ids"][key]
           for key, source, target, _ in TABLE4A_DIRECTIONS}
    return evaluate_cross_sim_transfer(
        pools, directions, device=device, shared_ids_by_direction=ids,
        shortlist_k=settings["k"], rbo_p=settings["p"],
    )


def _compute_table5_and_s10_incomplete_external(device: torch.device) -> list[dict[str, Any]]:
    """Reproduce Main Paper Table 5 and Supplement Table S10(b) from frozen masks & Dojo folds."""
    dojo = load_dojo_budget_data(device=device)
    masks_cfg = load_frozen_masks()
    mids = dojo["model_ids"]
    all_masks = list(masks_cfg["random_6_of_22_masks"])
    stress_seed = STRESS_FILL_SEED
    if int(masks_cfg["stress_scenarios"]["seed"]) != stress_seed:
        raise ValueError("Bundled external-mask seed does not match frozen settings.")
    gen = torch.Generator(device="cpu").manual_seed(stress_seed)
    repeats = STRESS_REPEATS
    if int(masks_cfg["stress_scenarios"]["repeats_per_scenario"]) != repeats:
        raise ValueError("Bundled external-mask repeat count does not match frozen settings.")
    for scen_key in ("external_leader_missing", "pi_family_missing"):
        spec = masks_cfg["stress_scenarios"][scen_key]
        covered = list(spec["covered"])
        uncovered = [m for m in mids if m not in covered]
        precomputed = spec.get("random_fills")
        for rep_idx in range(repeats):
            fill_id = (
                int(precomputed[rep_idx])
                if precomputed
                else uncovered[int(torch.randint(len(uncovered), (1,), generator=gen).item())]
            )
            all_masks.append(
                {
                    "mask_id": f"{scen_key}_{rep_idx:02d}",
                    "kind": scen_key,
                    "covered": covered,
                    "random_fill": fill_id,
                }
            )
    return evaluate_incomplete_external_dojo(
        mids=mids,
        u_scores=dojo["u_map"],
        ext_scores=dojo["ext_available_map"],
        task_matrix=dojo["task_matrix"],
        fold_weights=dojo["fold_weights"],
        fold_verify_idx=dojo["fold_verify_idx"],
        full_weights=dojo["full_weights"],
        masks=all_masks,
    )


def _compute_table_s1a_twin_coverage(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Reproduce Supplement Table S1(a) from Table S26 panel U scores & 4-model 50-task matrices."""
    twin4 = load_twin_4model_task_matrices(device=device)
    mids = twin4["model_ids"]
    if tuple(mids) != TWIN_COVERAGE_IDS:
        raise ValueError("Bundled Twin candidates do not match frozen S1(a) settings.")
    pairs = torch.combinations(torch.arange(TWIN_TASKS, device=device, dtype=torch.long), r=2)
    weights = uniform_fold_weights(TWIN_TASKS, pairs)

    rows: list[dict[str, Any]] = []
    for entry in frozen["table_s26_twin_coverage_panel_u"]:
        x = torch.tensor([entry["scores"][str(m)] for m in mids], device=device, dtype=torch.float64)
        for cond, cond_label in (("clean", "Standard"), ("randomized", "Randomized")):
            y_mat = twin4["matrices"][cond]
            y_mean = y_mat.mean(dim=0)
            b_row = evaluate_budget_table(y_mat, pairs, weights, {"U": x}, budgets=((2, 2),))[0]
            rows.append(
                {
                    "panel": entry["panel"],
                    "condition": cond_label,
                    "coverage": entry["coverage"],
                    "spearman_rho": float(rank_metrics(x, y_mean)["spearman"].item()),
                    "rbo_p05": float(rbo_expected(x, y_mean, p=RBO_P).item()),
                    "top_pick_regret_pp": topk_regret(x, y_mean, k=1)["regret_pp"],
                    "verified_regret_pp": b_row["regret_pp"],
                    "exclusion_loss_pp": b_row["exclusion_loss_pp"],
                }
            )
    return rows


def _compute_table_s3_subpools(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Report Supplement Table S3 subpool correlations and run a Twin 11-choose-5 subpool check."""
    rows: list[dict[str, Any]] = [
        dict(ref, note="table_s3_reference")
        for ref in frozen["table_s3_subpools_reference"]
    ]
    # Live PyTorch CUDA enumeration check on the active 11-model Twin pool (11 choose 5 = 462 subpools).
    twin_active = [r for r in frozen["candidate_scores_69"] if r["setting"] == "Twin"]
    u_twin = torch.tensor([r["U_0pct"] for r in twin_active], device=device, dtype=torch.float64)
    y_twin = torch.tensor([r["downstream_score"] for r in twin_active], device=device, dtype=torch.float64)
    live_check = subpool_metric_correlations(u_twin, y_twin, subpool_size=5)
    rows.append({"source": "Twin_active_11c5_check", **live_check, "note": "live_cuda_subpool_check"})
    return rows


def _compute_table_s11_rank_fusion(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Reproduce Supplement Table S11: Dojo 22-pool union and Coliseum-M -> Dojo 5-model fusion."""
    dojo = load_dojo_budget_data(device=device)
    col_m = {int(r["model_id"]): r for r in frozen["candidate_scores_69"] if r["setting"] == "Coliseum M"}
    return evaluate_shortlist_union_and_rank_fusion(
        dojo_mids=dojo["model_ids"],
        dojo_u=dojo["u_map"],
        dojo_ext=dojo["ext_available_map"],
        authentic_ext_ids=dojo["authentic_external_ids"],
        coliseum_m_u={m: float(col_m[m]["U_0pct"]) for m in FUSION_COL_M_IDS},
        coliseum_m_lb={m: float(col_m[m]["downstream_score"]) for m in FUSION_COL_M_IDS},
        task_matrix=dojo["task_matrix"],
        fold_weights=dojo["fold_weights"],
        fold_verify_idx=dojo["fold_verify_idx"],
    )


def _compute_table_s14_call_positions(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Reproduce Supplement Table S14 & Main Fig. 6(a): 5 relative call positions A..E (0..100%)."""
    settings = [
        ("Dojo", "Dojo", "downstream_score"),
        ("Twin standard", "Twin", "downstream_score"),
        ("Twin randomized", "Twin", "twin_randomized"),
        ("Casa365", "Casa365", "downstream_score"),
        ("Coliseum I", "Coliseum I", "downstream_score"),
        ("Coliseum M", "Coliseum M", "downstream_score"),
        ("Coliseum S", "Coliseum S", "downstream_score"),
        ("Coliseum R", "Coliseum R", "downstream_score"),
    ]
    by_pool: dict[str, list[dict[str, Any]]] = {}
    for rec in frozen["candidate_scores_69"]:
        by_pool.setdefault(rec["setting"], []).append(rec)

    pos_fields = [("A_0pct", "U_0pct"), ("B_25pct", "U_25pct"), ("C_50pct", "U_50pct"), ("D_75pct", "U_75pct"), ("E_100pct", "U_100pct")]
    rows: list[dict[str, Any]] = []
    for label, pool_key, target_field in settings:
        pool = by_pool[pool_key]
        y = torch.tensor([r[target_field] for r in pool], device=device, dtype=torch.float64)
        row: dict[str, Any] = {"setting": label, "n_models": len(pool)}
        for pos_name, field in pos_fields:
            x = torch.tensor([r[field] for r in pool], device=device, dtype=torch.float64)
            stat = ranking_summary(x, y, p=RBO_P)
            row[f"{pos_name}_rho"] = stat["spearman_rho"]
            row[f"{pos_name}_rbo"] = stat["rbo_p05"]
            row[f"{pos_name}_R1_pp"] = stat["direct_regret_pp"]
        rows.append(row)
    return rows


def _compute_table_s24_shared_disagreement(frozen: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Reproduce Supplement Tables S23-S24: 7 shared Dojo/Twin base models disagreement."""
    shared = frozen["table_s23_shared_dojo_twin_7"]
    dojo_map = {int(r["model_id"]): float(r["dojo_progress"]) for r in shared}
    twin_c = {int(r["model_id"]): float(r["twin_standard"]) for r in shared}
    twin_r = {int(r["model_id"]): float(r["twin_randomized"]) for r in shared}
    return evaluate_shared_base_disagreement(dojo_map, twin_c, twin_r, device=device)


def reproduce_all_simulation_tables(
    output_dir: Path | None = None,
    device: str | None = None,
    section: str = "main",
) -> dict[str, Any]:
    """Write simulation table outputs as Markdown, CSV, and JSON."""
    initialized = paper_settings(section)
    dev = default_device(device)
    out = output_dir or (OUTPUT_ROOT / "reproduced_tables")
    out.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen_tables() if section in ("all", "main", "table1", "table3a", "supplement") else {}

    results: dict[str, Any] = {"device": str(dev), "section": section,
        "unresolved_original_settings": {k:[v for v in x if x[v] is None] for k,x in initialized.items() if None in x.values()}}
    md_sections: list[str] = ["# QH Align -- Reproduced Simulation Tables", ""]

    if section in ("all", "table1", "main"):
        t1 = _compute_table1_sim_rankings(frozen, dev)
        results["table1_sim_rankings"] = t1
        _write_csv(out / "table1_sim_rankings.csv", t1)
        md_sections += [
            "## Main Table 1: Simulation Ranking Evaluation",
            _md_table(
                ["Benchmark", "Setting", "N", "S2 rho", "U rho", "S2 RBO", "Rand RBO", "U RBO", "S2 R", "Rand R", "U R", "S2 Excl", "Rand Excl", "U Excl"],
                [
                    [
                        r["benchmark"],
                        r["setting"],
                        r["n_models"],
                        f"{r['s2_rho']:.3f}",
                        f"{r['u_rho']:.3f}",
                        f"{r['s2_rbo']:.3f}",
                        f"{r['rand_rbo']:.3f}",
                        f"{r['u_rbo']:.3f}",
                        f"{r['s2_direct_R_pp']:.2f}",
                        f"{r['rand_direct_R_pp']:.2f}",
                        f"{r['u_direct_R_pp']:.2f}",
                        f"{r['s2_top2_excl_pp']:.2f}",
                        f"{r['rand_top2_excl_pp']:.2f}",
                        f"{r['u_top2_excl_pp']:.2f}",
                    ]
                    for r in t1
                ],
            ),
            "",
        ]

    if section in ("all", "table3a", "main"):
        t3a = _compute_table3a_budget(frozen, dev)
        results["table3a_budgeted_selection"] = t3a
        flat_t3a = [dict(setting=k, **row) for k, grp in t3a.items() for row in grp]
        _write_csv(out / "table3a_budgeted_selection.csv", flat_t3a)
        md_sections += [
            "## Main Table 3(a): Budgeted Model Selection in Simulation",
            _md_table(
                ["Setting", "Method", "Budget", "Regret (pp)", "Exclusion (pp)", "Verification Err (pp)", "Folds"],
                [
                    [
                        r["setting"],
                        r["method"],
                        r["budget"],
                        f"{r['regret_pp']:.4f}",
                        f"{r['exclusion_loss_pp']:.4f}",
                        f"{r['verification_error_pp']:.4f}",
                        r["fold_count"],
                    ]
                    for r in flat_t3a
                ],
            ),
            "",
        ]

    if section in ("all", "table4a", "main"):
        archived_t4a = _compute_main_table4a_archived(dev)
        results["table4a_sim_transfer_archived"] = archived_t4a
        _write_csv(out / "table4a_sim_transfer_archived.csv", archived_t4a)
        md_sections += [
            "## Main Table 4(a): Cross-Simulation Transfer",
            _md_table(
                ["Source -> Target", "IDs", "LB rho", "U rho", "LB RBO", "U RBO", "LB R(1,0)", "U R(1,0)", "LB Excl", "U Excl"],
                [[f"{r['source']} -> {r['target']}", r["shared_models"],
                  f"{r['lb_spearman']:.3f}", f"{r['u_spearman']:.3f}",
                  f"{r['lb_rbo']:.3f}", f"{r['u_rbo']:.3f}",
                  f"{r['lb_direct_regret_pp']:.2f}", f"{r['u_direct_regret_pp']:.2f}",
                  f"{r['lb_top2_excl_pp']:.2f}", f"{r['u_top2_excl_pp']:.2f}"] for r in archived_t4a],
            ),
            "",
        ]

    if section in ("all", "supplement"):
        t4a = _compute_table4a_and_s9_transfer(frozen, dev)
        results["table4a_s9_sim_transfer"] = t4a
        _write_csv(out / "table4a_s9_sim_transfer.csv", t4a)
        lb_wins = sum(1 for r in t4a if r["lb_top2_excl_pp"] <= 1e-9)
        u_wins = sum(1 for r in t4a if r["u_top2_excl_pp"] <= 1e-9)
        md_sections += [
            f"## Active-Pool Intersection Transfer (Winner retained: LB {lb_wins}/{len(t4a)} vs U {u_wins}/{len(t4a)})",
            _md_table(
                ["Source -> Target", "N", "LB rho", "U rho", "LB RBO", "U RBO", "LB R(1,0)", "U R(1,0)", "LB Excl", "U Excl"],
                [
                    [
                        f"{r['source']} -> {r['target']}",
                        r["n_shared"],
                        f"{r['lb_spearman']:.3f}",
                        f"{r['u_spearman']:.3f}",
                        f"{r['lb_rbo']:.3f}",
                        f"{r['u_rbo']:.3f}",
                        f"{r['lb_direct_regret_pp']:.2f}",
                        f"{r['u_direct_regret_pp']:.2f}",
                        f"{r['lb_top2_excl_pp']:.2f}",
                        f"{r['u_top2_excl_pp']:.2f}",
                    ]
                    for r in t4a
                ],
            ),
            "",
        ]

    if section in ("all", "table5", "main", "supplement"):
        t5 = _compute_table5_and_s10_incomplete_external(dev)
        results["table5_s10_incomplete_external"] = t5
        _write_csv(out / "table5_s10_incomplete_external.csv", t5)
        md_sections += [
            "## Main Table 5 & Supp. Table S10(b): Incomplete External Scores on RoboDojo",
            _md_table(
                ["Scenario", "Method", "Covered", "R(1,0) pp", "R(2,2) pp", "Exclusion pp", "Verif. Loss pp", "R(2,2) Range"],
                [
                    [
                        r["scenario"],
                        r["method"],
                        f"{r['covered_count']}/22",
                        f"{r['R_1_0_pp']:.3f}",
                        f"{r['R_2_2_pp']:.3f}",
                        f"{r['exclusion_loss_pp']:.4f}",
                        f"{r['verification_loss_pp']:.4f}",
                        f"{r['R_2_2_min_pp']:.3f}-{r['R_2_2_max_pp']:.3f}",
                    ]
                    for r in t5
                ],
            ),
            "",
        ]

    if section == "supplement":
        registry = load_config_json("model_registry.json")
        s1a = _compute_table_s1a_twin_coverage(frozen, dev)
        s3 = _compute_table_s3_subpools(frozen, dev)
        s11 = _compute_table_s11_rank_fusion(frozen, dev)
        s14 = _compute_table_s14_call_positions(frozen, dev)
        s24 = _compute_table_s24_shared_disagreement(frozen, dev)
        results.update(
            {
                "table_s1a_twin_coverage": s1a,
                "table_s3_subpools": s3,
                "table_s11_rank_fusion": s11,
                "table_s14_call_positions": s14,
                "table_s24_shared_disagreement": s24,
                "frozen_supplement_tables": {
                    "table_s1b_archived_dojo_multigrid": frozen["table_s1b_archived_dojo_multigrid"],
                    "table_s1c_observation_subgrids": frozen["table_s1c_observation_subgrids"],
                    "table_s4a_task_group_holdout": frozen["table_s4a_task_group_holdout"],
                    "table_s4b_trajectory_allocation": frozen["table_s4b_trajectory_allocation"],
                    "table_s5_fixed_budget_b30": frozen["table_s5_fixed_budget_b30"],
                    "table_s6_budget_sweep": frozen["table_s6_budget_sweep"],
                    "table_s7_specialist_sizes": frozen["table_s7_specialist_sizes"],
                    "table_s8_specialist_categories": frozen["table_s8_specialist_categories"],
                    "table_s15_taskwise_first_vs_last": frozen["table_s15_taskwise_first_vs_last"],
                    "table_s16_action_block_depth": frozen["table_s16_action_block_depth"],
                    "table_s17_same_call_readouts": frozen["table_s17_same_call_readouts"],
                    "table_s18_alignment_metrics": frozen["table_s18_alignment_metrics"],
                    "table_s19_shuffled_pairing": frozen["table_s19_shuffled_pairing"],
                    "table_s20_groot_dojo_specialization": frozen["table_s20_groot_dojo_specialization"],
                    "table_s22_model_count": len(registry["models"]),
                    "table_s27_archived_depth_pools": frozen["table_s27_archived_depth_pools"],
                },
            }
        )
        _write_csv(out / "table_s1a_twin_coverage.csv", s1a)
        _write_csv(out / "table_s3_subpools.csv", s3)
        _write_csv(out / "table_s11_rank_fusion.csv", s11)
        _write_csv(out / "table_s14_call_positions.csv", s14)
        _write_csv(out / "table_s24_shared_disagreement.csv", s24)

        md_sections += [
            "## Supp. Table S1(a): Twin Partial Target-Task Coverage",
            _md_table(
                ["Panel", "Condition", "Coverage", "rho", "RBO", "R(1,0) pp", "R(2,2) pp", "Exclusion pp"],
                [
                    [
                        r["panel"],
                        r["condition"],
                        r["coverage"],
                        f"{r['spearman_rho']:.3f}",
                        f"{r['rbo_p05']:.3f}",
                        f"{r['top_pick_regret_pp']:.3f}",
                        f"{r['verified_regret_pp']:.3f}",
                        f"{r['exclusion_loss_pp']:.4f}",
                    ]
                    for r in s1a
                ],
            ),
            "",
            "## Supp. Table S3: Subpool Metric Correlation with Negative Exclusion Loss",
            _md_table(
                ["Source", "Subpools", "Spearman", "-MMRV", "LCS", "RBO"],
                [
                    [
                        r["source"],
                        r["subpool_count"],
                        f"{r['spearman_vs_neg_excl']:.3f}",
                        f"{r['neg_mmrv_vs_neg_excl']:.3f}",
                        f"{r['lcs_vs_neg_excl']:.3f}",
                        f"{r['rbo_vs_neg_excl']:.3f}",
                    ]
                    for r in s3
                ],
            ),
            "",
            "## Supp. Table S11: External Top Pick Retention and Dual-Domain U Rank Fusion",
            _md_table(
                ["Pool", "Rule", "Shortlist IDs", "R(2,2) pp", "Exclusion pp", "Verif. Loss pp"],
                [
                    [
                        r["pool"],
                        r["rule"],
                        r["shortlist"],
                        f"{r['R_2_2_pp']:.3f}",
                        f"{r['exclusion_loss_pp']:.3f}",
                        f"{r['verification_loss_pp']:.3f}",
                    ]
                    for r in s11
                ],
            ),
            "",
            "## Supp. Table S14: Native Call Position Comparison (rho / RBO / Direct R pp)",
            _md_table(
                ["Setting", "A (0%)", "B (25%)", "C (50%)", "D (75%)", "E (100%)"],
                [
                    [
                        r["setting"],
                        f"{r['A_0pct_rho']:.3f}/{r['A_0pct_rbo']:.3f}/{r['A_0pct_R1_pp']:.2f}",
                        f"{r['B_25pct_rho']:.3f}/{r['B_25pct_rbo']:.3f}/{r['B_25pct_R1_pp']:.2f}",
                        f"{r['C_50pct_rho']:.3f}/{r['C_50pct_rbo']:.3f}/{r['C_50pct_R1_pp']:.2f}",
                        f"{r['D_75pct_rho']:.3f}/{r['D_75pct_rbo']:.3f}/{r['D_75pct_R1_pp']:.2f}",
                        f"{r['E_100pct_rho']:.3f}/{r['E_100pct_rbo']:.3f}/{r['E_100pct_R1_pp']:.2f}",
                    ]
                    for r in s14
                ],
            ),
            "",
            "## Supp. Table S24: Shared 7-Model Dojo <-> Twin Ranking Disagreement",
            _md_table(
                ["Source -> Target", "rho", "RBO", "Reversed Pairs", "Top-Pick Regret pp"],
                [
                    [
                        f"{r['source']} -> {r['target']}",
                        f"{r['spearman_rho']:.3f}",
                        f"{r['rbo_p05']:.3f}",
                        f"{r['reversed_pairs']}/{r['comparable_pairs']}",
                        f"{r['top_pick_regret_pp']:.2f}",
                    ]
                    for r in s24
                ],
            ),
            "",
        ]

    (out / "simulation_tables_summary.md").write_text("\n".join(md_sections), encoding="utf-8")
    (out / "simulation_tables_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return results


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all QH Align simulation tables on GPU/CPU.")
    parser.add_argument(
        "--section",
        default="main",
        choices=("all", "main", "table1", "table3a", "table4a", "table5", "supplement"),
    )
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available else cpu)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for MD/CSV/JSON tables")
    parser.add_argument("--inspect-settings", action="store_true")
    parser.add_argument("--inspect-inputs", action="store_true", help="List resolved replay inputs without computing results")
    parser.add_argument("--require-complete-history", action="store_true")
    args = parser.parse_args()
    try:
        settings = paper_settings(args.section, require_complete=args.require_complete_history)
    except ValueError as exc:
        parser.error(str(exc))
    if args.inspect_inputs:
        section = args.section
        try:
            files = []
            if section != "table4a":
                files.append(resolve_config("frozen_simulation_tables.json"))
            if section in ("all", "main", "table3a", "table5", "supplement"):
                files += [resolve_config("frozen_external_masks.json"),
                          resolve_benchmark_data("robodojo_task_matrix.json")]
            if section in ("all", "main", "table3a", "supplement"):
                files.append(resolve_benchmark_data("robotwin_task_matrix.json"))
            if section == "supplement":
                files.append(resolve_config("model_registry.json"))
            inputs = {"section": section, "files": [input_file_identity(p) for p in files]}
            if section in ("all", "main", "table4a"):
                inputs["table4a"] = {
                    "input": "historical_settings.table4a_score_inputs",
                    "directions": table4a_score_inputs()[1],
                }
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(inputs, indent=2))
        return
    if args.inspect_settings:
        print(json.dumps(settings, indent=2))
        return
    out = args.output_dir or (OUTPUT_ROOT / "reproduced_tables")
    reproduce_all_simulation_tables(output_dir=out, device=args.device, section=args.section)
    print(f"Reproduced simulation tables written to {out}")

"""Typed JSON loaders for bundled simulation benchmarks and configuration tables."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from paths import REPO_ROOT, resolve_benchmark_data, resolve_config
from selection.budget import dojo_category_fold_weights
from selection.transfer import compute_external_source_percentiles


def input_file_identity(path: Path) -> dict[str, Any]:
    """Describe a resolved input file path and size."""
    resolved = path.resolve()
    try:
        location = resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        location = resolved.name
    return {"path": location, "bytes": resolved.stat().st_size}


def load_config_json(filename: str) -> dict[str, Any]:
    """Read a JSON configuration file from configs/."""
    path = resolve_config(filename)
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmark_json(filename: str) -> dict[str, Any]:
    """Read a structured simulation benchmark JSON file from data/benchmarks/."""
    path = resolve_benchmark_data(filename)
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen_tables() -> dict[str, Any]:
    """Load consolidated simulation benchmark and ablation tables from configs/frozen_simulation_tables.json."""
    return load_config_json("frozen_simulation_tables.json")


def load_frozen_masks() -> dict[str, Any]:
    """Load frozen 6/22 random masks and structured missingness specs from configs/frozen_external_masks.json."""
    return load_config_json("frozen_external_masks.json")


def load_frozen_latin_permutations() -> dict[str, Any]:
    """Load all 10 frozen N=16 cyclic Latin block permutations from data/benchmarks/frozen_latin_permutations.json."""
    return load_benchmark_json("frozen_latin_permutations.json")


def load_dojo_budget_data(
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Load 22-model, 34-task RoboDojo strict-success task matrix, 561 folds, and source scores.

    Constructs the exact [34, 22] strict-success matrix from data/benchmarks/robodojo_task_matrix.json,
    computes all 561 two-task verification folds with equal 4-category macro weights, and aggregates
    external simulation benchmark percentile ranks directly on PyTorch (CUDA float64).
    """
    dojo_data = load_benchmark_json("robodojo_task_matrix.json")
    frozen = load_frozen_tables()
    masks_cfg = load_frozen_masks()

    mids = sorted(int(m) for m in dojo_data["model_ids"])
    categories: dict[str, str] = {}
    for cat_name, cat_tasks in dojo_data["task_categories"].items():
        for task_id in cat_tasks:
            categories[str(task_id)] = str(cat_name)
    tasks = sorted(categories.keys())

    models_blob = dojo_data["models"]
    matrix_rows: list[list[float]] = []
    for task_id in tasks:
        cat = categories[task_id]
        row_vals: list[float] = []
        for mid in mids:
            m_tasks = models_blob[str(mid)]
            if cat == "Generalization":
                base_sr = float(m_tasks[task_id]["successRate"])
                rand_sr = float(m_tasks[f"{task_id}_random"]["successRate"])
                row_vals.append(0.5 * (base_sr + rand_sr))
            else:
                row_vals.append(float(m_tasks[task_id]["successRate"]))
        matrix_rows.append(row_vals)

    task_matrix = torch.tensor(matrix_rows, device=device, dtype=torch.float64)
    fold_verify_idx = torch.combinations(
        torch.arange(len(tasks), device=device, dtype=torch.long),
        r=2,
    )
    fold_weights = dojo_category_fold_weights(tasks, categories, fold_verify_idx)

    cat_counts = {cat: sum(1 for t in tasks if categories[t] == cat) for cat in set(categories.values())}
    full_weights = torch.tensor(
        [1.0 / (len(cat_counts) * cat_counts[categories[t]]) for t in tasks],
        device=device,
        dtype=torch.float64,
    )

    dojo_records = {
        int(rec["model_id"]): rec
        for rec in frozen["candidate_scores_69"]
        if rec["setting"] == "Dojo"
    }
    u_map = {m: float(dojo_records[m]["U_0pct"]) for m in mids}
    s2_map = {m: float(dojo_records[m]["S2"]) for m in mids}

    ext_pools: dict[str, dict[str, dict[int, float]]] = {
        "Twin": {"clean": {}},
        "Casa365": {"overall": {}},
        "Coliseum": {},
    }
    for rec in frozen["candidate_scores_69"]:
        mid = int(rec["model_id"])
        setting = str(rec["setting"])
        if setting == "Twin":
            ext_pools["Twin"]["clean"][mid] = float(rec["downstream_score"])
        elif setting == "Casa365":
            ext_pools["Casa365"]["overall"][mid] = float(rec["downstream_score"])
        elif setting.startswith("Coliseum "):
            ext_pools["Coliseum"].setdefault(setting, {})[mid] = float(rec["downstream_score"])

    ext_stats = compute_external_source_percentiles(mids, ext_pools, device=device)
    ext_avail_map = {m: float(v) for m, v in zip(mids, ext_stats["available"].tolist())}
    ext_filled_map = {m: float(v) for m, v in zip(mids, ext_stats["filled"].tolist())}
    authentic_ext_ids = sorted(int(m) for m in masks_cfg["authentic_external_ids"])

    return {
        "model_ids": mids,
        "authentic_external_ids": authentic_ext_ids,
        "tasks": tasks,
        "categories": categories,
        "task_matrix": task_matrix,
        "fold_weights": fold_weights,
        "fold_verify_idx": fold_verify_idx,
        "full_weights": full_weights,
        "u_map": u_map,
        "s2_map": s2_map,
        "ext_available_map": ext_avail_map,
        "ext_filled_map": ext_filled_map,
    }


def _load_twin_task_matrices_for_ids(
    pool_key: str,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Load [50 tasks, M models] RoboTwin Clean and Randomized matrices from robotwin_task_matrix.json."""
    data = load_benchmark_json("robotwin_task_matrix.json")
    mids = [int(m) for m in data[pool_key]]
    tasks = list(data["tasks"])
    models_blob = data["models"]

    matrices: dict[str, torch.Tensor] = {}
    for cond in ("clean", "randomized"):
        cols = [[float(v) for v in models_blob[str(mid)][cond]] for mid in mids]
        matrices[cond] = torch.tensor(cols, device=device, dtype=torch.float64).T
    return {"model_ids": mids, "tasks": tasks, "matrices": matrices}


def load_twin_6model_task_matrices(
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Load the 6-model [1, 2, 4, 22, 31, 34] x 50-task RoboTwin Clean and Randomized matrices."""
    return _load_twin_task_matrices_for_ids("budget_pool_ids", device=device)


def load_twin_4model_task_matrices(
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Load the 4-model [1, 2, 28, 34] x 50-task RoboTwin matrices for partial task-coverage replay."""
    return _load_twin_task_matrices_for_ids("coverage_pool_ids", device=device)

"""Initialization parameters for the simulation settings."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import json
from math import isfinite

import os
from pathlib import Path


def _config(name):
    base = Path(os.environ.get("QH_ALIGN_REPO_ROOT", Path(__file__).resolve().parents[1]))
    directory = Path(os.environ.get("QH_ALIGN_CONFIG_ROOT", base / "configs"))
    return json.loads((directory / name).read_text(encoding="utf-8"))


INPUT_GROUPS = _config("observations.json")
LATIN_BY_GROUP = _config("latin.json")
BINDINGS = _config("capture_bindings.json")



RBO_P = 0.5
QH_GRID_N = 16
QH_ACTION_PREFIX = 4
QH_LATIN_SEED = 613002
S2_HORIZON = 7
S2_NEIGHBORS = 10
RELATIVE_CALL_POSITIONS = (0., .25, .50, .75, 1.)
TABLE3_BUDGETS = ((1, 0), (2, 1), (2, 2))
TWIN_BUDGET_IDS = (1, 2, 4, 22, 31, 34)
TWIN_COVERAGE_IDS = (1, 2, 28, 34)
TWIN_TASKS = 50
STRESS_FILL_SEED = 20261118
MASK_SELECTION_SEED = 20261117
STRESS_REPEATS = 16
FUSION_COL_M_IDS = (1, 4, 5, 10, 16)
PAIRING_SEED = 6140501
PAIRING_DRAWS = 128
EQUALIZED_PHI_Q = .5
FIXED_BUDGET_SEED = 20261105
BUDGET_SWEEP_SEED = 20261107
VERIFICATION_DRAWS = 8192

TABLE4A_DIRECTIONS: tuple[tuple[str, str, str, tuple[int, ...]], ...] = (
    ("twin_to_col_m", "Twin", "Coliseum M", (1, 4, 5, 10, 28)),
    ("col_m_to_twin", "Coliseum M", "Twin", (1, 4, 5, 10, 28)),
    ("dojo_to_casa", "Dojo", "Casa365", (1, 4, 16, 29)),
    ("dojo_to_col_m", "Dojo", "Coliseum M", (1, 4, 5, 10)),
)
TABLE4A_SCORE_SOURCE = dict(
    archive="QH_decision_metrics_20261105.zip",
    member="outputs/model_inputs.csv",
    columns=("benchmark", "model_id", "base_stage", "ability", "U"),
    base_stage="action_pretrained_base",
    identity_join="same archived base-weight model_id",
    endpoint_by_benchmark={"Dojo":"public aggregate progress","Twin":"clean, 50-task success rate",
        "Casa365":"official 50-task overall score","Coliseum M":"public manipulation progress"},
)
# CSV decimal strings for the simulation cells used by Table 4(a).
# Every setting has a downstream score; target U is required for target settings.
_TABLE4A_SCORE_ROWS: dict[str, dict[int, tuple[str, str | None]]] = {
    "Dojo": {1: ("11.44", None), 4: ("3.48", None), 5: ("2.85", None),
        10: ("11.15", None), 16: ("20.07", None), 29: ("17.18", None)},
    "Twin": {1: ("70.66", "0.914170589229506"), 4: ("46.42", "0.8631779804347818"),
        5: ("43.6", "0.41749830532956433"), 10: ("93.3", "0.9274043253642269"),
        28: ("66.8", "0.9885159075624563")},
    "Casa365": {1: ("16.9", "0.9054998081759367"), 4: ("14.8", "0.9163759175146571"),
        16: ("57.4", "0.9777327852839328"), 29: ("38.2", "0.9325389062526204")},
    "Coliseum M": {1: ("58.199999999999996", "0.9507465664016299"),
        4: ("34.699999999999996", "0.9046759130216366"), 5: ("43.8", "0.45295217774620156"),
        10: ("37.0", "0.9562587899599129"), 28: ("63.19899999999999", "0.9944138597845036")},
}


def table4a_score_inputs() -> tuple[dict[str, dict[int, dict[str, float]]], list[tuple[str, str]]]:
    """Load the Table 4(a) metric inputs."""
    pools: dict[str, dict[int, dict[str, float]]] = {}
    directions: list[tuple[str, str]] = []
    for key, source, target, ids in TABLE4A_DIRECTIONS:
        directions.append((source, target))
        for label in (source, target):
            pool = pools.setdefault(label, {})
            for model_id in ids:
                entry = _TABLE4A_SCORE_ROWS.get(label, {}).get(model_id)
                if entry is None or (label == target and entry[1] is None):
                    raise ValueError(f"Missing Table 4(a) input: {key}/{label}/{model_id}.")
                ability, u = entry
                scores = {"downstream": float(ability)}
                if u is not None:
                    scores["U"] = float(u)
                if not all(isfinite(v) for v in scores.values()):
                    raise ValueError(f"Non-finite Table 4(a) input: {key}/{label}/{model_id}.")
                pool[model_id] = scores
    return pools, directions


PAPER_RUNS = {
    "table1": dict(rbo_p=RBO_P, n_models={"dojo":22,"twin":11,"casa365":7,"coliseum":(7,7,7,8)}, prefix=QH_ACTION_PREFIX, grid=(16,16), final_capture_binding="capture_bindings.json"),
    "table3a": dict(budgets=TABLE3_BUDGETS, dojo_tasks=34, dojo_folds=561, twin_tasks=TWIN_TASKS, twin_folds=1225, twin_ids=TWIN_BUDGET_IDS),
    "table4a": dict(k=2, p=RBO_P, pool_sizes={key:len(ids) for key, _, _, ids in TABLE4A_DIRECTIONS},
        direction_member_ids={key:ids for key, _, _, ids in TABLE4A_DIRECTIONS},
        exact_score_binding=TABLE4A_SCORE_SOURCE),
    "table5": dict(random_seed=MASK_SELECTION_SEED, stress_seed=STRESS_FILL_SEED, repeats=STRESS_REPEATS, pool=22, external=8, retained=6, k=2, v=2, folds=561),
    "twin_coverage": dict(ids=TWIN_COVERAGE_IDS, task_counts=(1,2,4,8), frames_per_task=(16,8,4,2), task_order=("lift pot","move medicine bottle onto pad","open laptop","stack blocks","rotate QR code","place can in basket","flip switch","scan object"), selection_seed=20261117, noise_seeds=tuple(range(613020,613036)), k=2, v=2, folds=1225, final_observation_ids=None),
    "table5_fusion": dict(col_m_ids=FUSION_COL_M_IDS, k=2, v=2, folds=561, rank_weights=(.5,.5)),
    "fig6_call_positions": dict(positions=RELATIVE_CALL_POSITIONS, rounding="half_up", delta_quantiles=(.25,.50,.75), dojo_tasks=34, twin_tasks=TWIN_TASKS, twin_ids=TWIN_BUDGET_IDS, exact_final_native_call_map="model_registry.json:actual_calls"),
    "fig6_action_depth": dict(depths=(.25,.50,.75,1.), panels=("B0","B1"), pool_ids={"dojo":(1,2,3,4,5,8,9,10,11,12,13,14,15,16,17,19,22,24,29,34),"twin":(1,2,4,5,8,9,10,11,14,18,21,28,29,31,34,35),"casa":(1,4,16,25,27,29,30,32,33,35,36,37)}, final_kernel_binding=None),
    "fig6_readouts": dict(readouts=("last_action_block","action_head_input","native_prediction","clean_estimate"), score_directions=(1,1,1,-1), k=2, final_kernel_binding=None),
    "fig6_metrics": dict(k_neighbors=4, code_epsilon=1e-6, shortlist_k=2, cosine_tie_order="stable_row", final_kernel_binding=None),
}

CAPTURE_GROUPS = {
    ("robodojo", None): "dojo_readout_fix",
    ("robotwin", None): "twin_archived",
    ("robocasa365", None): "casa365_A",
    ("robocoliseum", "instruction"): "coliseum_D",
    ("robocoliseum", "manip"): "coliseum_D",
    ("robocoliseum", "spatial"): "coliseum_D",
    ("robocoliseum", "robust"): "coliseum_robust_reset",
}


def _key(model_id, bench, board):
    return (int(model_id), bench, None if board in (None, "", "None") else board)


@lru_cache(maxsize=1)
def _model_index():
    index = {}
    for model in _config("model_registry.json")["models"]:
        for cfg in model["benchmarks"]:
            key = _key(model["model_id"], cfg["benchmark"], cfg.get("board"))
            item = {**model, **cfg}
            del item["benchmarks"]
            native = item.pop("native_settings")
            binding = BINDINGS[item["capture_id"]]
            if key in index or native["effective_channels"] != item["effective_channels"]:
                raise ValueError(f"Inconsistent capture settings for {key}")
            index[key] = (item, dict(lineage=binding["phase"], model_id=key[0],
                                     benchmark=key[1], board=key[2], native_settings=native,
                                     grids=binding["grids"]))
    if len(index) != len(BINDINGS) or len(index) != 69:
        raise ValueError("Invalid native inventory")
    return index


def model_settings(model_id, bench, board=None, phase=None):
    key = _key(model_id, bench, board)
    if key not in _model_index():
        raise ValueError(f"Unknown simulation configuration {key}")
    identity, contract = _model_index()[key]
    selected = phase in (None, contract["lineage"], "primary")
    return deepcopy(dict(identity=identity, available_contract_phases=(contract["lineage"],),
                         native_contract=contract if selected else None))


def model_grids(model_id, bench, board, panel):
    contract = model_settings(model_id, bench, board)["native_contract"]
    grids = capture_grids(bench, board, panel)
    for grid in grids:
        key = f"{panel}_g{grid['grid_index']:02d}"
        grid.update(contract_phase=contract["lineage"], source_capture=contract["grids"][key])
    return grids


def capture_grids(bench, board, panel, group=None, task_id=None):
    if panel not in ("B0", "B1"):
        raise ValueError(f"Unknown archived panel {panel!r}.")
    group = group or CAPTURE_GROUPS.get((bench, board))
    if not group or group not in INPUT_GROUPS:
        raise ValueError(f"No archived input group for {bench!r}/{board!r}.")
    chunks = defaultdict(list)
    for row in INPUT_GROUPS[group]:
        if (row["benchmark"], row.get("board"), row["panel_id"]) == (bench, board, panel):
            if task_id is None or row["task_id"] == task_id:
                chunks[row["grid_id"]].append(row)
    if not chunks:
        raise ValueError(f"No archived grid for {group!r}/{bench!r}/{board!r}/{panel!r}/{task_id!r}.")
    out = []
    for index, rows in sorted(chunks.items()):
        rows = sorted(rows, key=lambda r: r["observation_slot"])
        if [r["observation_slot"] for r in rows] != list(range(QH_GRID_N)):
            raise ValueError(f"Ambiguous or incomplete archived observation grid {index}.")
        seeds = {r["frozen_latin_seed"] for r in rows}
        bases = {r["frozen_Q_seed_base"] for r in rows}
        if len(seeds) != 1 or len(bases) != 1:
            raise ValueError(f"Conflicting archive seed metadata for grid {index}.")
        latin, base = next(iter(seeds)), next(iter(bases))
        obs, noise = LATIN_BY_GROUP[group][str(latin)]
        out.append(dict(benchmark=bench, board=board, panel_id=panel, grid_index=index, input_group=group,
            contract_phase="primary", task_id=task_id, latin_seed=latin, q_seed_base=base,
            noise_seeds=tuple(range(base, base+QH_GRID_N)), pi_O=obs, pi_Q=noise, observations=rows,
            observations_per_grid=QH_GRID_N, noise_draws_per_grid=QH_GRID_N, queries_per_grid=QH_GRID_N**2,
            query_source="observations.json"))
    return deepcopy(out)


def settings_fingerprint(settings):
    """Return a human-readable grid label."""
    grid = settings.get("grid", settings)
    return f"{grid['benchmark']}_{grid.get('board') or 'all'}_{grid['panel_id']}_g{grid['grid_index']:02d}"


def paper_settings(section, require_complete=False):
    if section in ("all", "main"):
        records = PAPER_RUNS
    elif section == "fig3":
        records = {"table1":PAPER_RUNS["table1"]}
    elif section == "fig6":
        records = {k:v for k,v in PAPER_RUNS.items() if k.startswith("fig6_")}
    elif section == "table5":
        records = {k:PAPER_RUNS[k] for k in ("table5","table5_fusion")}
    elif section == "supplement":
        records = {}
    else:
        records = {section:PAPER_RUNS[section]}
    if require_complete:
        if "table4a" in records:
            table4a_score_inputs()
        missing = [f"{name}.{field}" for name, values in records.items() for field,value in values.items() if value is None]
        if missing:
            raise ValueError("Missing original settings: " + ", ".join(missing))
    return deepcopy(records)

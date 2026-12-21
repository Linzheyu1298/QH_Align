# QH Align · Simulation code

**QH Align: Pre-Adaptation Selection of Vision Language Action Models via First-Step Noise–Representation Alignment**

QH Align ranks frozen policies from a small set of demonstration frames. Linear CKA measures how well the first-step action representation (`H`) preserves the geometry of the initial action noise (`Q`).

This release covers the simulation experiments; real-robot data are not included due to third-party data ownership and licensing requirements.

## Reading guide

[Replay the paper results](#replay-the-main-results) · [Capture from public checkpoints](docs/NATIVE_CAPTURE_GUIDE.md) · [See all 69 scores](data/reference_tables/supp_table_s22_s27_candidate_registry_and_scores.md#table-s25-per-candidate-simulation-scores-all-69-configurations)

| Goal | Start here | Related code |
| --- | --- | --- |
| Reproduce a paper result | [Table and figure index](docs/PAPER_SIMULATION_MAP.md) | [Table calculations](src/evaluation/tables.py) · [Figure plots](src/evaluation/figures.py) |
| Understand QH Align | [`score_grid`](src/alignment/qh_align.py) | [Pairing controls](src/alignment/controls.py) · [Other metrics](src/alignment/metrics.py) |
| Understand S² | [Sensory features](src/native_backends/v6_13_add/s2_readout.py) | [Future states](src/benchmarks/native_inputs.py) · [DTW and S²](src/baselines/s2_metric.py) |
| Trace a model | [Model ID → adapter and dependencies](src/native_backends/README.md) | [Checkpoint and readout settings](configs/model_registry.json) · [Capture loop](src/native_capture.py) |
| Follow model selection | [Rankings](src/selection/ranking.py) | [Verification budgets](src/selection/budget.py) · [Transfer and fusion](src/selection/transfer.py) |

## Repository map

| Directory | Contents |
| --- | --- |
| [`configs/`](configs/README.md) | [Model settings](configs/model_registry.json) · [Observation grid example](configs/README.md#trace-a-grid) · [Preprocessing files](configs/README.md#native-preprocessing-files) · [Saved scores](configs/frozen_simulation_tables.json) |
| [`data/`](data/README.md) | [Benchmark outcomes](data/README.md#benchmark-files) · [Reference tables by paper number](data/README.md#reference-tables) |
| [`docs/`](docs/) | [Replay inputs and outputs](docs/PAPER_SIMULATION_MAP.md) · [Native capture instructions](docs/NATIVE_CAPTURE_GUIDE.md) |
| [`envs/`](envs/README.md) | Offline, PyTorch and JAX environments |
| [`scripts/`](scripts/) | [Prepare assets](scripts/prepare_native_assets.py) · [Coliseum resets](scripts/prepare_coliseum_resets.py) · [Capture Q/H](scripts/capture_qh_align.py) · [Capture S²](scripts/capture_s2_baseline.py) · [Replay tables](scripts/reproduce_simulation_tables.py) · [Plot figures](scripts/plot_simulation_figures.py) |
| [`src/`](src/) | [Paths](src/paths.py) · [Grid construction](src/historical_settings.py) · [Observation loading](src/benchmarks/native_inputs.py) · [Model registry](src/models/registry.py) · [Model adapters](src/native_backends/README.md) |
| [`tests/`](tests/) | [Panel settings](tests/test_historical_settings.py) · [Model and grid coverage](tests/test_native_inventory.py) |

## Replay the main results

Run from the repository root on Linux with Conda installed. Set `QH_ALIGN_DATA_ROOT` to a directory on your data disk. Replay uses the bundled scores and task outcomes.

```bash
export QH_ALIGN_DATA_ROOT="/data/qh-align"
bash envs/setup_offline_env.sh
PY="$QH_ALIGN_DATA_ROOT/envs/qh_align_offline/bin/python"

"$PY" scripts/reproduce_simulation_tables.py --section main --device cpu
"$PY" scripts/plot_simulation_figures.py --figure all --device cpu
```

Tables 1, 3(a), 4(a) and 5 go to `outputs/reproduced_tables/`. Figures 3 and 6 go to `outputs/reproduced_figures/`. For a single result, use its [table or figure flag](docs/PAPER_SIMULATION_MAP.md).

## Capture Q/H and S² from public assets

The [model index](src/native_backends/README.md) covers 31 policies across 69 settings. Inspect the [SmolVLA configuration on RoboDojo](configs/README.md#trace-a-grid) with Python 3.11 or later.

```bash
python scripts/capture_qh_align.py --benchmark robodojo --model-id 6 --mode inspect
```

Follow the [capture guide](docs/NATIVE_CAPTURE_GUIDE.md) to prepare the checkpoint and demonstrations, run both scores and read the outputs.

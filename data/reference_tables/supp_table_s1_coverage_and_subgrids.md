# Supplement Tables S1(a), S1(b), S1(c), and S26: Task Coverage and Observation Subgrids

Reference values for partial target-task coverage on RoboTwin (4 task-level candidates: `1: pi0.5`, `2: X-VLA`, `28: GigaBrain-0.7`, `34: ABot-M0`), RoboDojo multi-grid comparison, and matched observation subgrids (8 vs 16 observations).
All regret and loss values are in percentage points (pp).

## Table S1(a): RoboTwin Task Coverage at Fixed Observation Budget

Coverage levels sample 1 (`A`), 2 (`B`), 4 (`C`), or 8 (`D`) target tasks from `partial_coverage_tasks_ordered` in `data/benchmarks/observation_panel_design.json` while evaluating against all 50 RoboTwin tasks (`1,225` two-task verification folds). Coverage levels with identical outcomes share a row.

| Panel | Target Condition | Coverage | Tasks Sampled | Spearman rho | RBO | Top-Pick Regret (pp) | Verified Regret (pp) | Exclusion Loss (pp) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | Standard | A | 1 | 0.000 | 0.333 | 3.860 | 1.393 | 0.0008 |
| B0 | Standard | B--D | 2, 4, 8 | 0.400 | 0.375 | 3.860 | 1.393 | 0.0008 |
| B0 | Randomized | A | 1 | 1.000 | 1.000 | 0.000 | 1.749 | 0.0000 |
| B0 | Randomized | B--D | 2, 4, 8 | 0.800 | 0.958 | 0.000 | 1.749 | 0.0000 |
| B1 | Standard | A--D | 1, 2, 4, 8 | 0.400 | 0.375 | 3.860 | 1.393 | 0.0008 |
| B1 | Randomized | A--D | 1, 2, 4, 8 | 0.800 | 0.958 | 0.000 | 1.749 | 0.0000 |

## Table S26: Panel-Level Mixed-Observation `U` at Each Task-Coverage Level

| Panel | Coverage | Tasks | `pi0.5` (ID 1) | `X-VLA` (ID 2) | `GigaBrain-0.7` (ID 28) | `ABot-M0` (ID 34) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0 | A | 1 | 0.924568 | 0.380344 | 0.998824 | 0.383977 |
| B0 | B | 2 | 0.927093 | 0.503767 | 0.995079 | 0.458417 |
| B0 | C | 4 | 0.921597 | 0.614264 | 0.992317 | 0.543343 |
| B0 | D | 8 | 0.926781 | 0.669603 | 0.990891 | 0.603694 |
| B1 | A | 1 | 0.925739 | 0.418368 | 0.998806 | 0.384853 |
| B1 | B | 2 | 0.936167 | 0.538066 | 0.994801 | 0.404463 |
| B1 | C | 4 | 0.937500 | 0.645181 | 0.991791 | 0.496155 |
| B1 | D | 8 | 0.929846 | 0.677428 | 0.985709 | 0.653743 |

## Table S1(b): RoboDojo Multi-Grid Comparison

Evaluated on the 20-model RoboDojo pool across 42 tasks (`861` two-task splits) comparing 1 grid (`Small set`) vs 3 grids (`Large set`).

| Target Condition | Small Set (1 Grid, pp) | Large Set (3 Grids, pp) |
| --- | ---: | ---: |
| Dojo strict success | 1.340 | **1.206** |

## Table S1(c): Matched Observation Subgrids (8 vs 16 Observations)

Matched noise count and block length averaged over resampled replays (pp).

| Target Condition | Observation Set | Verified Regret (pp) | Exclusion Loss (pp) | Verification Loss (pp) |
| --- | --- | ---: | ---: | ---: |
| Dojo strict success | Small set (8 obs) | 3.354460 | 0.127872 | 3.226588 |
| Dojo strict success | Large set (16 obs) | 3.109899 | 0.000000 | 3.109899 |
| Twin standard | Small set (8 obs) | 1.393435 | 0.000833 | 1.392602 |
| Twin standard | Large set (16 obs) | 1.393435 | 0.000833 | 1.392602 |
| Twin randomized | Small set (8 obs) | 1.748571 | 0.000000 | 1.748571 |
| Twin randomized | Large set (16 obs) | 1.748571 | 0.000000 | 1.748571 |

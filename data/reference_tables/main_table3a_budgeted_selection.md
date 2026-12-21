# Main Table 3(a): Budgeted Model Selection in Simulation

Reference values for Main Paper Table 3(a).
Strict-success regret `R(L, T)` is reported in percentage points (pp) after shortlisting the top `L` candidates and verifying them on `T` shared tasks, evaluated on the held-out task collection.

- **RoboDojo**: 22 active models across 34 evaluation tasks (`34 choose 2 = 561` two-task verification folds, equal 1/4 macro weight across `Generalization`, `Precision`, `Long-Horizon`, and `Memory`).
- **RoboTwin (Clean and Randomized)**: 6 task-level models (`[1: pi0.5, 2: X-VLA, 4: pi0, 22: RDT, 31: LingBot-VLA-v2, 34: ABot-M0]`) across 50 canonical tasks (`50 choose 2 = 1,225` two-task verification folds).
- **`R(2, 1)` protocol**: Uses the same pre-reserved 2-task folds and averages single-task verification selection probabilities over the two tasks in each pair, evaluated on the identical held-out test weights.
- **Baselines**: `S^2` uses reference motion; `Ext.` uses available external benchmark rankings (aggregated percentile rank across external simulation benchmarks); `Fixed` prioritizes `pi0.5`; `Rand.` selects uniformly without prior evidence; `Clean rank` uses Twin clean scores as a privileged within-benchmark reference for Twin randomized evaluation.

## RoboDojo (22 Models, 561 Folds)

| Budget | `S^2` (pp) | `Ext.` (pp) | `Fixed` (pp) | `Rand.` (pp) | `U` (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `R(1, 0)` | 15.085 | 7.147 | 15.412 | 17.418 | **0.0015** |
| `R(2, 1)` | 16.384 | 8.531 | 14.902 | 15.247 | **2.966** |
| `R(2, 2)` | 15.800 | 7.364 | 14.272 | 14.562 | **3.110** |

## RoboTwin: Clean (6 Models, 1,225 Folds)

| Budget | `S^2` (pp) | `Ext.` (pp) | `Fixed` (pp) | `Rand.` (pp) | `U` (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `R(1, 0)` | 36.120 | **0.000** | 22.860 | 31.777 | **0.000** |
| `R(2, 1)` | 0.737 | **0.233** | 20.070 | 21.291 | **0.233** |
| `R(2, 2)` | 0.015 | **0.000** | 19.442 | 20.553 | **0.000** |

## RoboTwin: Randomized (6 Models, 1,225 Folds)

| Budget | `S^2` (pp) | `Ext.` (pp) | `Fixed` (pp) | `Rand.` (pp) | `U` (pp) | *Clean rank* (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `R(1, 0)` | 62.440 | **0.000** | 46.800 | 56.105 | **0.000** | 0.000 |
| `R(2, 1)` | **0.000** | 1.911 | 39.450 | 41.163 | 1.911 | 1.911 |
| `R(2, 2)` | **0.000** | 0.040 | 37.973 | 40.582 | 0.040 | 0.040 |

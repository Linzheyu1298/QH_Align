# Supplement Tables S5, S6, S7, and S8: Verification Budget Sweeps and Task Specialists

Reference values for fixed-budget verification (`B=30` model-task evaluations), minimum verification budgets to reach target regret thresholds, and specialist coverage across RoboDojo task categories.
All losses and gaps are reported in percentage points (pp).

## Table S5: RoboDojo Replay with a Fixed Budget (`B = 30` Model-Task Scores)

| Shortlist Rule | Verification Setup | Exclusion Loss (pp) | Verification Loss (pp) | Final Regret (pp) |
| --- | :---: | ---: | ---: | ---: |
| `U` | A | 3.3382 | 1.4146 | 4.7528 |
| `U` or `C` | B | 0.3132 | 3.8575 | 4.1707 |
| `U` | C | 0.0061 | 6.5614 | 6.5675 |
| Uniform random | B | 11.7257 | 1.3046 | 13.0303 |
| Random distinct families | B | 12.0418 | 1.3826 | 13.4244 |

## Table S6: Minimum Number of Model-Task Scores Needed to Reach Regret Targets

| Regret Target | Mixed `U` (Model-Task Scores) | Uniform Random (Model-Task Scores) | Budget Reduction |
| --- | ---: | ---: | ---: |
| A | 30 | 285 | 9.5x |
| B | 15 | 170 | 11.3x |

## Table S7: Shortlist Coverage of Task Specialists Across Shortlist Size Levels

| Size Level | Max Category Gap, `U` (pp) | Max Category Gap, `C` (pp) | Task Exclusion, `U` (pp) | Task Exclusion, `C` (pp) | Task Exclusion, Random (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 12.7500 | 40.1117 | 10.2383 | 11.9205 | 22.3624 |
| B | 6.5542 | 6.5542 | 4.7619 | 4.7619 | 18.3486 |
| C | 0.8325 | 0.8325 | 1.3807 | 1.3807 | 15.6693 |
| D | 0.8325 | 0.0000 | 1.3331 | 1.2062 | 13.6678 |

## Table S8: Mean Category-Level Performance Gap with a Shortlist

Comparison of screening using historical scores from other RoboDojo categories against mixed-observation `U` and fixed-observation `C`.

| Target Category | Other-Category History (pp) | Mixed `U` (pp) | Fixed `C` (pp) |
| --- | ---: | ---: | ---: |
| Generalization | 0.0000 | 0.0000 | 0.0000 |
| Fine control (Precision) | 1.5863 | 0.0000 | 0.0000 |
| Long horizon | 0.0000 | 0.0000 | 0.0000 |
| Memory | 38.3317 | 0.0000 | 0.0000 |
| Open-ended | 0.8325 | 0.8325 | 0.8325 |

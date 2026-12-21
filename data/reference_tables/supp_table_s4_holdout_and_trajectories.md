# Supplement Tables S4(a) and S4(b): Task-Group Holdouts and Twin Trajectory Allocation

Reference values for held-out task-group evaluation and trajectory allocation ablations on RoboDojo and RoboTwin.
All regret values are verified strict-success regrets in percentage points (pp).

## Table S4(a): Verified Regret with Target Task Groups Held Out

| Target Condition | Other-Group `U` (pp) | Target-Group `U` (pp) | All-Group `U` (pp) | Other-Group History (pp) | Uniform Random (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dojo strict success | 6.283 | 12.427 | 3.393 | 15.119 | 20.381 |
| Twin standard | 3.901 | 3.901 | -- | 8.355 | 7.104 |
| Twin randomized | 1.174 | 1.174 | -- | 1.174 | 15.066 |

## Table S4(b): RoboTwin Trajectory Allocation Comparison (`U` vs `S^2`)

Comparison of verified regret (pp) under original vs independent trajectory allocations across standard (clean) and randomized RoboTwin evaluations.

| Score and Observation Source | Standard, Original (pp) | Standard, Independent (pp) | Randomized, Original (pp) | Randomized, Independent (pp) |
| --- | ---: | ---: | ---: | ---: |
| Other-group `U` | 3.901 | 3.901 | 1.174 | 1.174 |
| Target-group `U` | 3.901 | 3.901 | 1.174 | 1.174 |
| Other-group `S^2` | 5.585 | 7.534 | 7.868 | 20.002 |
| Target-group `S^2` | 9.919 | 7.585 | 9.230 | 22.510 |

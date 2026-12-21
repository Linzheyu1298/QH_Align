# Main Table 5 and Supplement Tables S10(a)--S10(b): Incomplete External Scores on RoboDojo

Reference values for pre-adaptation selection under incomplete external benchmark coverage on RoboDojo (22 candidates, 561 two-task verification folds).
All regret, exclusion loss, and verification loss values are in percentage points (pp) under strict task success.

## Main Table 5: Incomplete External Scores Summary

| Method | Six External Scores (6/22) `R(2,2)` (pp) | Six External Scores (6/22) Excl. (pp) | External First Choice Unavailable `R(2,2)` (pp) | External First Choice Unavailable Excl. (pp) | pi-Family External Unavailable `R(2,2)` (pp) | pi-Family External Unavailable Excl. (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| External only | 11.010 | 10.638 | 15.623 | 15.085 | 7.364 | 7.147 |
| External + random | 10.834 | 10.180 | 17.058 | 16.674 | 7.403 | 6.829 |
| External + uncovered `U` | **2.811** | 0.0015 | **0.458** | 0.0015 | 4.385 | 0.0015 |
| Target-`U` only | 3.110 | **0.000** | 3.110 | **0.000** | **3.110** | **0.000** |

## Supplement Table S10(a): 16 Frozen 6/22 External Coverage Masks (`seed=20261117`)

Eight Dojo candidates have external simulation scores (`[1, 4, 5, 8, 10, 16, 22, 34]`).
Each frozen mask keeps 6 of those 8 covered and records the paired random-fill ID drawn from the remaining 16 uncovered candidates.

| Mask ID | Covered Candidate IDs | Random-Fill ID |
| ---: | --- | ---: |
| 0 | 1, 5, 8, 10, 16, 22 | 47 |
| 1 | 1, 4, 5, 10, 16, 22 | 34 |
| 2 | 1, 4, 5, 10, 22, 34 | 15 |
| 3 | 1, 4, 5, 8, 10, 34 | 22 |
| 4 | 1, 4, 5, 8, 22, 34 | 16 |
| 5 | 1, 4, 5, 8, 10, 22 | 3 |
| 6 | 1, 4, 5, 10, 16, 22 | 17 |
| 7 | 1, 4, 5, 8, 10, 34 | 16 |
| 8 | 1, 5, 8, 16, 22, 34 | 56 |
| 9 | 1, 4, 5, 8, 10, 22 | 19 |
| 10 | 1, 4, 8, 10, 16, 22 | 9 |
| 11 | 5, 8, 10, 16, 22, 34 | 9 |
| 12 | 1, 4, 8, 10, 16, 22 | 13 |
| 13 | 4, 5, 8, 16, 22, 34 | 56 |
| 14 | 1, 5, 10, 16, 22, 34 | 4 |
| 15 | 1, 4, 5, 8, 10, 34 | 3 |

## Supplement Table S10(b): Full Regret Decomposition Across All Three Coverage Conditions

| Coverage Condition | Screening Method | Top-Pick Regret (pp) | Verified Regret `R(2,2)` (pp) | Exclusion Loss (pp) | Verification Loss (pp) | Verified Range Across Repeats (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random masking (6/22, 16 masks) | External only | 13.343 | 11.010 | 10.6384 | 0.3715 | 7.364--15.849 |
| Random masking (6/22, 16 masks) | External + random fill | 13.343 | 10.834 | 10.1804 | 0.6536 | 4.385--22.704 |
| Random masking (6/22, 16 masks) | External + uncovered `U` | 13.343 | 2.811 | 0.0015 | 2.8095 | 0.458--4.385 |
| Random masking (6/22, 16 masks) | External + all-pool `U` | 13.343 | 2.811 | 0.0015 | 2.8095 | 0.458--4.385 |
| Random masking (6/22, 16 masks) | Target `U` only | 0.000 | 3.110 | 0.0000 | 3.1099 | 3.110--3.110 |
| External top pick hidden (ID 16 removed) | External only | 22.348 | 15.623 | 15.0848 | 0.5386 | 15.623--15.623 |
| External top pick hidden (ID 16 removed) | External + random fill | 22.348 | 17.058 | 16.6737 | 0.3840 | 0.458--22.706 |
| External top pick hidden (ID 16 removed) | External + uncovered `U` | 22.348 | 0.458 | 0.0015 | 0.4564 | 0.458--0.458 |
| External top pick hidden (ID 16 removed) | External + all-pool `U` | 22.348 | 0.458 | 0.0015 | 0.4564 | 0.458--0.458 |
| External top pick hidden (ID 16 removed) | Target `U` only | 0.000 | 3.110 | 0.0000 | 3.1099 | 3.110--3.110 |
| OpenPI family hidden (IDs 1, 4, 14, 15 removed) | External only | 7.146 | 7.364 | 7.1474 | 0.2165 | 7.364--7.364 |
| OpenPI family hidden (IDs 1, 4, 14, 15 removed) | External + random fill | 7.146 | 7.403 | 6.8288 | 0.5742 | 6.745--8.097 |
| OpenPI family hidden (IDs 1, 4, 14, 15 removed) | External + uncovered `U` | 7.146 | 4.385 | 0.0015 | 4.3833 | 4.385--4.385 |
| OpenPI family hidden (IDs 1, 4, 14, 15 removed) | External + all-pool `U` | 7.146 | 4.385 | 0.0015 | 4.3833 | 4.385--4.385 |
| OpenPI family hidden (IDs 1, 4, 14, 15 removed) | Target `U` only | 0.000 | 3.110 | 0.0000 | 3.1099 | 3.110--3.110 |

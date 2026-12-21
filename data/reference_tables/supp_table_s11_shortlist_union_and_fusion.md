# Supplement Table S11: Shortlist Union and Rank Fusion Verification Replay

Reference values for Supplement Table S11 evaluating target verification replay (`R(2, 2)`) on RoboDojo (561 two-task folds) when retaining the external top pick and combining external leaderboard rankings with target-observation QH Align (`U`).
All losses are reported in percentage points (pp).

- **Dojo (22 models)**: Full active RoboDojo candidate pool (`22` models).
- **Coliseum-M -> Dojo (5 shared models)**: Shared candidate subset `[1: pi0.5, 4: pi0, 5: GR00T N1.7, 10: InternVLA-A1.5, 16: Xiaomi-Robotics-1]`.

| Candidate Pool | Screening Rule | Verified Regret `R(2,2)` (pp) | Exclusion Loss (pp) | Verification Loss (pp) |
| --- | --- | ---: | ---: | ---: |
| Dojo (22 models) | External top two | 7.364 | 7.147 | 0.217 |
| Dojo (22 models) | External top pick + target `U` | 4.385 | 0.001 | 4.383 |
| Dojo (22 models) | Target `U` top two | 3.110 | 0.000 | 3.110 |
| Coliseum-M -> Dojo (5 models) | Source top two | 0.652 | 0.000 | 0.652 |
| Coliseum-M -> Dojo (5 models) | Source top pick + target `U` | 0.412 | 0.000 | 0.412 |
| Coliseum-M -> Dojo (5 models) | Target `U` top two | 0.412 | 0.000 | 0.412 |
| Coliseum-M -> Dojo (5 models) | Equal-weight fusion of source and target `U` ranks | 0.412 | 0.000 | 0.412 |

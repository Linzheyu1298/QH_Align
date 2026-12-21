# Main Table 4(a) and Supplement Table S9: Cross-Simulation Transfer

Reference values comparing transferred source simulation leaderboards (`LB`) against target-observation QH Align (`U`) on shared candidate pools across simulation benchmarks.
Direct regret `R(1,0)` and top-two shortlist exclusion (`Two-Excl.`) are reported in percentage points (pp).

## Main Table 4(a): Four Representative Simulation -> Simulation Directions

| Source -> Target | Shared Models | Spearman rho (`LB`) | Spearman rho (`U`) | RBO (`LB`) | RBO (`U`) | Direct `R` (`LB`, pp) | Direct `R` (`U`, pp) | Two-Excl. (`LB`, pp) | Two-Excl. (`U`, pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Twin -> Col-M | 5 | 0.100 | **0.500** | 0.318 | **0.818** | 26.20 | **0.00** | 5.00 | **0.00** |
| Col-M -> Twin | 5 | 0.100 | **0.700** | 0.318 | **0.375** | **26.50** | **26.50** | 22.64 | **0.00** |
| Dojo -> Casa | 4 | **1.000** | 0.800 | **1.000** | 0.958 | **0.00** | **0.00** | **0.00** | **0.00** |
| Dojo -> Col-M | 4 | **0.400** | 0.000 | **0.833** | 0.333 | **0.00** | 21.20 | **0.00** | **0.00** |

## Supplement Table S9: All 20 Directed Simulation -> Simulation Pairs

Shortlist top-two exclusion loss (pp) by transfer direction. The summary row reports how many of the 20 directions retain the target winner in the top-two shortlist (`0.00` pp exclusion loss).

| Transfer Direction | Source Leaderboard Exclusion Loss (pp) | Target-Observation `U` Exclusion Loss (pp) |
| --- | ---: | ---: |
| Dojo -> Twin | 0.00 | 0.00 |
| Dojo -> Casa365 | 0.00 | 0.00 |
| Dojo -> Coliseum-I | 0.00 | 0.00 |
| Dojo -> Coliseum-M | 0.00 | 0.00 |
| Dojo -> Coliseum-S | 0.00 | 0.00 |
| Twin -> Dojo | 0.00 | 0.00 |
| Twin -> Casa365 | 0.00 | 0.00 |
| Twin -> Coliseum-I | 7.06 | 0.00 |
| Twin -> Coliseum-M | 5.00 | 0.00 |
| Twin -> Coliseum-S | 11.69 | 0.00 |
| Casa365 -> Dojo | 0.00 | 0.00 |
| Casa365 -> Twin | 0.00 | 0.00 |
| Casa365 -> Coliseum-I | 0.00 | 0.00 |
| Coliseum-I -> Dojo | 0.00 | 0.00 |
| Coliseum-I -> Twin | 22.64 | 0.00 |
| Coliseum-I -> Casa365 | 0.00 | 0.00 |
| Coliseum-M -> Dojo | 0.00 | 0.00 |
| Coliseum-M -> Twin | 22.64 | 0.00 |
| Coliseum-S -> Dojo | 0.00 | 0.00 |
| Coliseum-S -> Twin | 22.64 | 0.00 |
| **Directions retaining target winner** | **14 / 20** | **20 / 20** |

## Shared-Candidate Protocol (Supplement Sec. S3)

Each direction uses the shared base-model identities listed below:

| Benchmark Pair | Shared Candidates per Direction |
| --- | ---: |
| Dojo <-> Twin | 11 |
| Dojo <-> Casa365 | 4 |
| Twin <-> Casa365 | 3 |
| Dojo <-> Coliseum-I / -M / -S | 5 / 4 / 4 |
| Twin <-> Coliseum-I / -M / -S | 5 / 5 / 5 |
| Casa365 <-> Coliseum-I | 3 |

The source-leaderboard method ranks shared candidates by source downstream scores; the target-observation method ranks them by `U` computed from target demonstrations. Both keep two candidates; target downstream scores are used only for evaluation. Exclusion loss is the best target score in the shared pool minus the best target score in the shortlist.

The `--section table4a` command evaluates the four Table 4(a) directions on these candidate pools; `--section supplement` reports active-pool intersections across all 20 pairs.

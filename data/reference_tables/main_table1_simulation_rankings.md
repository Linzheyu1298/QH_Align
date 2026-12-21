# Main Table 1: Simulation Ranking Evaluation

Reference values for Main Paper Table 1 across all four simulation benchmarks (8 evaluation conditions).
Dojo and Coliseum use progress scores; Twin uses strict task success rates; Casa365 uses its overall score.
Direct regret `R(1,0)` and top-two exclusion are reported in percentage points (pp).
`Overall` is the benchmark macro-average (averaging conditions within Twin and within Coliseum first, then averaging equally across the four benchmarks).

| Benchmark | Setting | Pool Size | Spearman rho (`S^2`) | Spearman rho (`U`) | RBO (`S^2`) | RBO (`Rand.`) | RBO (`U`) | Direct `R` (`S^2`, pp) | Direct `R` (`Rand.`, pp) | Direct `R` (`U`, pp) | Top-Two Excl. (`S^2`, pp) | Top-Two Excl. (`Rand.`, pp) | Top-Two Excl. (`U`, pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dojo | All tasks | 22 | 0.083 | **0.783** | 0.007 | 0.091 | **0.959** | 13.75 | 16.78 | **0.00** | 13.75 | 12.84 | **0.00** |
| Twin | Clean | 11 | 0.109 | **0.773** | 0.116 | 0.182 | **0.807** | 26.80 | 22.93 | **0.00** | 26.80 | 11.17 | **0.00** |
| Twin | Randomized | 11 | 0.282 | **0.809** | 0.122 | 0.182 | **0.809** | 25.38 | 40.88 | **0.00** | 25.38 | 20.43 | **0.00** |
| Coliseum | Instruction | 7 | 0.179 | **0.821** | 0.309 | 0.283 | **0.357** | 19.44 | 15.28 | **2.77** | **0.00** | 6.28 | 2.77 |
| Coliseum | Manipulation | 7 | -0.071 | **0.786** | 0.252 | 0.283 | **0.476** | **0.50** | 12.17 | **0.50** | 0.50 | 4.75 | **0.00** |
| Coliseum | Spatial | 7 | -0.679 | **0.714** | 0.120 | 0.283 | **0.315** | 34.06 | 26.57 | **14.17** | 34.06 | 17.12 | **14.17** |
| Coliseum | Robustness | 8 | 0.071 | **0.405** | **0.283** | 0.249 | 0.266 | 15.94 | 14.13 | **5.44** | **0.00** | 7.11 | 5.44 |
| Casa365 | Overall | 7 | -0.071 | **0.464** | 0.127 | 0.283 | **0.803** | 35.50 | 27.33 | **0.00** | 35.50 | 18.41 | **0.00** |
| **Overall** | **Benchmark macro-avg** | **69 configs** | **0.021** | **0.680** | **0.124** | **0.208** | **0.731** | **23.21** | **23.26** | **1.43** | **21.00** | **13.97** | **1.40** |

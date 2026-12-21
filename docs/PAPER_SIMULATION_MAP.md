# Simulation results by paper item

Use the [replay commands](../README.md#replay-the-main-results) with the flag in each row. Open the paper item for its reference values and the calculation for its source code.

| Paper item | Flag | Inputs | Calculation | Output |
| --- | --- | --- | --- | --- |
| [Table 1](../data/reference_tables/main_table1_simulation_rankings.md) | `--section table1` | [69 candidate scores](../configs/frozen_simulation_tables.json) | [Rankings and regret](../src/selection/ranking.py) | `table1_sim_rankings.csv` |
| [Table 3(a)](../data/reference_tables/main_table3a_budgeted_selection.md) | `--section table3a` | [Dojo](../data/benchmarks/robodojo_task_matrix.json) · [Twin](../data/benchmarks/robotwin_task_matrix.json) · [Scores](../configs/frozen_simulation_tables.json) | [Budgeted selection](../src/selection/budget.py) | `table3a_budgeted_selection.csv` |
| [Table 4(a)](../data/reference_tables/main_table4a_s9_cross_sim_transfer.md) | `--section table4a` | [`table4a_score_inputs`](../src/historical_settings.py) | [Cross-simulation transfer](../src/selection/transfer.py) | `table4a_sim_transfer_archived.csv` |
| [Table 5](../data/reference_tables/main_table5_s10_incomplete_external.md) | `--section table5` | [Dojo](../data/benchmarks/robodojo_task_matrix.json) · [Masks](../configs/frozen_external_masks.json) | [Incomplete external scores](../src/selection/transfer.py) | `table5_s10_incomplete_external.csv` |
| [Figure 3](../data/reference_tables/supp_table_s22_s27_candidate_registry_and_scores.md) | `--figure fig3` | [Candidate scores and S23](../configs/frozen_simulation_tables.json) | [Rankings across benchmarks](../src/evaluation/figures.py) | `fig3_sim_rankings` |
| [Figure 6](../data/reference_tables/supp_table_s14_s18_early_readout_ablations.md) | `--figure fig6` | [Candidate scores and S15–S18](../configs/frozen_simulation_tables.json) | [Readout ablations](../src/evaluation/figures.py) | `fig6_early_readout_ablations` |

[Tables](../src/evaluation/tables.py) go to `outputs/reproduced_tables/`. [Figures](../src/evaluation/figures.py) go to `outputs/reproduced_figures/` as PDF and PNG. Set `QH_ALIGN_OUTPUT_ROOT` to change the output root.

Use `--section supplement` for the supplementary replay. Browse the [reference tables](../data/README.md#reference-tables) by number.

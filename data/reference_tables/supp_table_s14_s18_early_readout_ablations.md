# Supplement Tables S14--S18: Early-Call, Depth, Readout, and Alignment Metric Ablations

Reference values for all simulation design ablations in the QH Align supplement.
Losses and regrets are reported in percentage points (pp).

## Table S14: Native Call Position Comparison (`0%` to `100%` Denoising Progress)

Each cell reports `Spearman rho / RBO / top-pick regret (pp)` across five evenly spaced native network calls: `A (0%, first)`, `B (25%)`, `C (50%)`, `D (75%)`, and `E (100%, last)`.

| Target Condition | A (`0%`, First) | B (`25%`) | C (`50%`) | D (`75%`) | E (`100%`, Last) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dojo | 0.783 / 0.959 / 0.00 | 0.728 / 0.895 / 0.00 | 0.651 / 0.395 / 4.67 | 0.487 / 0.202 / 4.67 | 0.383 / 0.206 / 19.40 |
| Twin standard | 0.773 / 0.807 / 0.00 | 0.673 / 0.798 / 0.00 | 0.627 / 0.298 / 26.80 | 0.455 / 0.240 / 26.80 | 0.445 / 0.273 / 26.80 |
| Twin randomized | 0.809 / 0.809 / 0.00 | 0.736 / 0.806 / 0.00 | 0.718 / 0.306 / 25.38 | 0.564 / 0.248 / 25.38 | 0.445 / 0.281 / 25.38 |
| Casa365 | 0.464 / 0.803 / 0.00 | 0.464 / 0.309 / 21.40 | 0.821 / 0.866 / 0.00 | 0.750 / 0.366 / 21.40 | 0.821 / 0.866 / 0.00 |
| Coliseum I | 0.821 / 0.357 / 2.77 | 0.821 / 0.440 / 2.77 | 0.821 / 0.440 / 2.77 | 0.893 / 0.482 / 2.77 | 0.786 / 0.476 / 2.77 |
| Coliseum M | 0.786 / 0.476 / 0.50 | 0.643 / 0.434 / 0.50 | 0.679 / 0.434 / 0.50 | 0.571 / 0.428 / 0.50 | 0.643 / 0.469 / 0.50 |
| Coliseum S | 0.714 / 0.315 / 14.17 | 0.821 / 0.440 / 14.17 | 0.786 / 0.440 / 14.17 | 0.679 / 0.434 / 14.17 | 0.607 / 0.434 / 14.17 |
| Coliseum R | 0.405 / 0.266 / 5.44 | 0.500 / 0.308 / 5.44 | 0.524 / 0.411 / 5.44 | 0.667 / 0.417 / 5.44 | 0.810 / 0.490 / 5.44 |

## Table S15: Task-Wise Paired Comparison of First Call vs Last Call

Win / tie / loss counts tasks where the first call (`0%`) achieves higher, equal, or lower Spearman rank correlation with per-task downstream performance than the last call (`100%`).

| Target Condition | First-Call Mean rho | Last-Call Mean rho | Median Difference | Difference IQR | Win / Tie / Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dojo (34 tasks) | 0.601 | 0.303 | 0.315 | [0.273, 0.368] | 33 / 0 / 1 |
| Twin standard (50 tasks) | 0.705 | 0.608 | 0.114 | [0.057, 0.145] | 44 / 2 / 4 |
| Twin randomized (50 tasks) | 0.662 | 0.521 | 0.171 | [0.114, 0.203] | 47 / 0 / 3 |

### Per-Task RoboDojo Breakdown (All 34 Evaluation Tasks)

| Category | Task ID | Min Progress (pp) | Max Progress (pp) | First-Call rho (`0%`) | Last-Call rho (`100%`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Generalization | `arrange_largest_number` | 0.000 | 10.435 | 0.7138 | 0.4521 |
| Precision | `build_tower` | 0.000 | 82.930 | 0.7610 | 0.4266 |
| Long-Horizon | `classify_objects` | 0.000 | 31.330 | 0.6942 | 0.4180 |
| Memory | `cover_blocks` | 0.000 | 100.000 | 0.8066 | 0.4293 |
| Precision | `deposit_coin` | 0.000 | 24.670 | 0.6663 | 0.3569 |
| Precision | `fasten_screws` | 0.000 | 40.200 | 0.7548 | 0.4237 |
| Long-Horizon | `fill_egg_holder` | 0.000 | 11.670 | 0.5625 | 0.2154 |
| Long-Horizon | `fill_pen_holder` | 0.130 | 44.730 | 0.6891 | 0.3976 |
| Generalization | `fold_clothes` | 0.400 | 47.330 | 0.7710 | 0.5162 |
| Generalization | `hang_mugs` | 0.200 | 15.665 | 0.7732 | 0.4598 |
| Memory | `imitate_sorting_sequence` | 0.000 | 2.500 | 0.7192 | 0.4537 |
| Precision | `insert_key` | 1.000 | 14.900 | 0.3235 | 0.2924 |
| Precision | `insert_tubes` | 0.400 | 71.730 | 0.6973 | 0.3202 |
| Long-Horizon | `make_kong` | 0.000 | 90.000 | 0.7000 | 0.3831 |
| Generalization | `make_toast` | 0.000 | 12.665 | 0.6533 | 0.4645 |
| Memory | `match_and_pick_from_conveyor` | 0.670 | 70.670 | 0.7396 | 0.4275 |
| Long-Horizon | `organize_table` | 0.330 | 57.670 | 0.7893 | 0.3915 |
| Generalization | `pack_objects_into_box` | 0.065 | 22.035 | 0.7658 | 0.4691 |
| Precision | `play_Xylophone` | 0.000 | 5.330 | 0.2889 | 0.1467 |
| Long-Horizon | `play_stacking_toy` | 0.000 | 1.200 | 0.4990 | 0.1347 |
| Long-Horizon | `play_tic_tac_toe` | 0.200 | 65.230 | 0.4684 | 0.1395 |
| Precision | `plug_in_charger` | 0.000 | 4.000 | 0.3771 | 0.0203 |
| Precision | `pour_balls_into_vase` | 0.000 | 46.000 | 0.8054 | 0.5337 |
| Generalization | `pour_liquid_into_cup` | 0.000 | 42.000 | 0.6782 | 0.3863 |
| Memory | `press_by_number` | 0.000 | 95.330 | 0.3073 | -0.1167 |
| Generalization | `push_T` | 0.000 | 0.665 | 0.2924 | 0.2236 |
| Long-Horizon | `put_bottles_into_dustbin` | 3.730 | 97.700 | 0.7922 | 0.4794 |
| Generalization | `sort_nesting_dolls_by_size` | 0.000 | 13.330 | 0.7335 | 0.3410 |
| Generalization | `stack_blocks` | 0.000 | 26.535 | 0.7664 | 0.3976 |
| Generalization | `stack_bowls` | 0.600 | 56.435 | 0.7211 | 0.4026 |
| Generalization | `store_laptop_and_headphones` | 0.265 | 44.400 | 0.7085 | 0.3379 |
| Memory | `swap_T` | 0.000 | 0.670 | 0.0172 | 0.0516 |
| Memory | `swap_blocks` | 0.000 | 18.670 | 0.3802 | -0.1030 |
| Generalization | `sweep_blocks` | 0.000 | 4.000 | 0.5474 | 0.1763 |

## Table S16: First-Call Action-Block Depth Comparison (Panels `B0 / B1`)

Each cell reports Spearman rho for observation panels `B0 / B1` across the depth-ablation pools (see Table S27).

| Target Condition | Depth A | Depth B | Depth C | Last Action Block | Action-Head Input |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dojo | 0.605 / 0.538 | 0.589 / 0.499 | 0.508 / 0.430 | 0.448 / 0.438 | **0.794 / 0.767** |
| Twin standard | 0.509 / 0.515 | 0.656 / 0.621 | 0.632 / 0.606 | 0.694 / 0.676 | **0.803 / 0.791** |
| Casa365 | 0.497 / 0.573 | 0.510 / 0.545 | 0.755 / 0.755 | 0.825 / 0.783 | **0.832 / 0.811** |

## Table S17: Same-Call Four-Tensor Readout Comparison

Comparison of four candidate readout tensors captured within the same first call (`0%`).

| Target Condition | Readout Tensor | Spearman rho | RBO | Top-Pick Regret (pp) | Exclusion Loss (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dojo progress | Last action block | 0.287 | 0.107 | 4.830 | 4.830 |
| Dojo progress | Action-head input | 0.756 | 0.959 | 0.000 | 0.000 |
| Dojo progress | Native prediction | 0.696 | 0.155 | 19.400 | 4.830 |
| Dojo progress | Clean-action estimate | 0.271 | 0.224 | 21.230 | 0.000 |
| Dojo strict success | Last action block | 0.331 | 0.108 | 7.146 | 7.146 |
| Dojo strict success | Action-head input | 0.756 | 0.958 | 0.000 | 0.000 |
| Dojo strict success | Native prediction | 0.719 | 0.155 | 20.125 | 7.146 |
| Dojo strict success | Clean-action estimate | 0.253 | 0.225 | 21.667 | 0.000 |
| Twin standard | Last action block | 0.691 | 0.803 | 0.000 | 0.000 |
| Twin standard | Action-head input | 0.773 | 0.807 | 0.000 | 0.000 |
| Twin standard | Native prediction | 0.727 | 0.465 | 0.080 | 0.000 |
| Twin standard | Clean-action estimate | 0.555 | 0.803 | 0.000 | 0.000 |
| Twin randomized | Last action block | 0.736 | 0.937 | 0.000 | 0.000 |
| Twin randomized | Action-head input | 0.809 | 0.809 | 0.000 | 0.000 |
| Twin randomized | Native prediction | 0.745 | 0.348 | 0.500 | 0.000 |
| Twin randomized | Clean-action estimate | 0.800 | 0.812 | 0.000 | 0.000 |
| Casa365 | Last action block | 0.536 | 0.809 | 0.000 | 0.000 |
| Casa365 | Action-head input | 0.464 | 0.803 | 0.000 | 0.000 |
| Casa365 | Native prediction | -0.143 | 0.136 | 33.500 | 33.500 |
| Casa365 | Clean-action estimate | -0.321 | 0.120 | 33.500 | 33.500 |
| Coliseum I | Last action block | 0.536 | 0.309 | 7.464 | 2.774 |
| Coliseum I | Action-head input | 0.821 | 0.357 | 2.774 | 2.774 |
| Coliseum I | Native prediction | 0.607 | 0.309 | 7.464 | 0.000 |
| Coliseum I | Clean-action estimate | 0.571 | 0.918 | 0.000 | 0.000 |
| Coliseum M | Last action block | 0.357 | 0.787 | 0.000 | 0.000 |
| Coliseum M | Action-head input | 0.786 | 0.476 | 0.500 | 0.000 |
| Coliseum M | Native prediction | 0.571 | 0.809 | 0.000 | 0.000 |
| Coliseum M | Clean-action estimate | 0.429 | 0.912 | 0.000 | 0.000 |
| Coliseum S | Last action block | 0.357 | 0.267 | 26.876 | 14.167 |
| Coliseum S | Action-head input | 0.714 | 0.315 | 14.167 | 14.167 |
| Coliseum S | Native prediction | 0.393 | 0.148 | 34.056 | 26.876 |
| Coliseum S | Clean-action estimate | 0.607 | 0.918 | 0.000 | 0.000 |
| Coliseum R | Last action block | 0.452 | 0.308 | 10.135 | 5.439 |
| Coliseum R | Action-head input | 0.405 | 0.266 | 5.439 | 5.439 |
| Coliseum R | Native prediction | 0.310 | 0.260 | 10.135 | 0.000 |
| Coliseum R | Clean-action estimate | 0.333 | 0.286 | 5.439 | 5.439 |

## Table S18: Alignment Metric Ablation

Each cell reports `Spearman rho / RBO / top-pick regret (pp) / exclusion loss (pp)`.

| Target Condition | Linear CKA | mNN (`k=4`) | Code-Based CKNNA (`k=4`) | Paper-Form CKNNA (`k=4`) |
| --- | ---: | ---: | ---: | ---: |
| Dojo | 0.783 / 0.959 / 0.00 / 0.00 | 0.836 / 0.959 / 0.00 / 0.00 | 0.839 / 0.334 / 4.83 / 0.00 | 0.860 / 0.959 / 0.00 / 0.00 |
| Twin standard | 0.773 / 0.807 / 0.00 / 0.00 | 0.618 / 0.304 / 26.80 / 0.00 | 0.645 / 0.804 / 0.00 / 0.00 | 0.555 / 0.304 / 26.80 / 0.00 |
| Twin randomized | 0.809 / 0.809 / 0.00 / 0.00 | 0.809 / 0.307 / 25.38 / 0.00 | 0.755 / 0.806 / 0.00 / 0.00 | 0.764 / 0.307 / 25.38 / 0.00 |
| Casa365 | 0.464 / 0.803 / 0.00 / 0.00 | 0.464 / 0.803 / 0.00 / 0.00 | 0.464 / 0.803 / 0.00 / 0.00 | 0.250 / 0.787 / 0.00 / 0.00 |
| Coliseum I | 0.821 / 0.357 / 2.77 / 2.77 | 0.857 / 0.372 / 2.77 / 2.77 | 0.821 / 0.357 / 2.77 / 2.77 | 0.821 / 0.357 / 2.77 / 2.77 |
| Coliseum M | 0.786 / 0.476 / 0.50 / 0.00 | 0.786 / 0.476 / 0.50 / 0.00 | 0.679 / 0.434 / 0.50 / 0.00 | 0.679 / 0.434 / 0.50 / 0.00 |
| Coliseum S | 0.714 / 0.315 / 14.17 / 14.17 | 0.893 / 0.456 / 14.17 / 0.00 | 0.821 / 0.440 / 14.17 / 0.00 | 0.821 / 0.440 / 14.17 / 0.00 |
| Coliseum R | 0.405 / 0.266 / 5.44 / 5.44 | 0.881 / 0.455 / 5.44 / 0.00 | 0.714 / 0.323 / 5.44 / 5.44 | 0.595 / 0.308 / 5.44 / 5.44 |

# Supplement Tables S22--S25 and S27: Native Interfaces, Shared Bases, and Per-Candidate Scores

Reference tables for the 31 simulation VLA models (69 benchmark configurations), shared Dojo/Twin bases, per-candidate simulation scores, and depth-ablation pools.

## Table S22: Native Simulation Interfaces and Registered Readouts

`NFE` counts the native action-network function evaluations on the full sampling path.

| ID | Checkpoint / Revision | Benchmark | Noise Shape | Scored Channels | Hidden Width | NFE | Readout Module |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `pi0.5` | Dojo, Twin | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 1 | `pi0.5` | Casa365 | `50 x 32` | 12 | 1024 | 10 | `action_out_proj` |
| 1 | `pi0.5` | Col. I/S/R | `50 x 32` | 16 | 1024 | 10 | `action_out_proj` |
| 1 | `pi0.5` | Col. M | `30 x 32` | 17 | 1024 | 10 | `action_out_proj` |
| 2 | `X-VLA` | Twin | `30 x 20` | 20 | 1024 | 10 | `transformer.action_decoder` |
| 3 | `MolmoAct2` | Dojo | `25 x 32` | 14 | 768 | 10 | `action_expert.final_layer.linear` |
| 4 | `pi0` | Dojo, Twin | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 4 | `pi0` | Casa365 | `50 x 32` | 12 | 1024 | 10 | `action_out_proj` |
| 4 | `pi0` | Col. I/S/R | `50 x 32` | 16 | 1024 | 10 | `action_out_proj` |
| 4 | `pi0` | Col. M | `30 x 32` | 17 | 1024 | 10 | `action_out_proj` |
| 5 | `GR00T N1.7 / 2fc962b973` | Dojo | `40 x 132` | 14 | 1536 | 4 | `action_head.model.proj_out_2` |
| 5 | `GR00T N1.7 / 2fc962b973` | Col. I/S/R | `40 x 132` | 16 | 1536 | 4 | `action_head.model.proj_out_2` |
| 5 | `GR00T N1.7 / 2fc962b973` | Col. M | `40 x 132` | 17 | 1536 | 4 | `action_head.model.proj_out_2` |
| 6 | `SmolVLA (single-task) / 5e8d12a6e2` | Dojo | `50 x 32` | 14 | 720 | 10 | `model.action_out_proj` |
| 8 | `InternVLA-A1` | Dojo | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 8 | `InternVLA-A1 / 08cf716d41` | Twin | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 9 | `Galaxea G0` | Dojo | `32 x 14` | 14 | 1024 | 10 | `action_decoder` |
| 10 | `InternVLA-A1.5` | Dojo | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 10 | `InternVLA-A1.5 / 325331b52f` | Twin | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 10 | `InternVLA-A1.5` | Col. I/S/R | `50 x 32` | 16 | 1024 | 10 | `action_out_proj` |
| 10 | `InternVLA-A1.5` | Col. M | `30 x 32` | 17 | 1024 | 10 | `action_out_proj` |
| 11 | `Galaxea G0.5` | Dojo | `32 x 20` | 14 | 1024 | 10 | `action_expert.output_proj` |
| 12 | `GO-1` | Dojo | `30 x 14` | 14 | 1024 | 5 | `final_layer` |
| 13 | `DM0` | Dojo | `50 x 32` | 26 | 1024 | 10 | `model.action_out_proj` |
| 14 | `Spatial Forcing` | Dojo | `50 x 32` | 14 | 1024 | 10 | Native `action_out_proj` |
| 15 | `KinRT` | Dojo | `50 x 32` | 14 | 1024 | 10 | Native `action_out_proj` |
| 16 | `Xiaomi-Robotics-1 / ee21d524b5` | Dojo | `30 x 60` | 14 | 1024 | 5 | `action_output_layer` |
| 16 | `Xiaomi-Robotics-1 / ee21d524b5` | Casa365 | `16 x 60` | 12 | 1024 | 5 | `action_output_layer` |
| 16 | `Xiaomi-Robotics-1 / ee21d524b5` | Col. I/M/S/R | `30 x 60` | 18 | 1024 | 5 | `action_output_layer` |
| 17 | `DM0.5-MEM` | Dojo | `50 x 32` | 14 | 1024 | 10 | `_action_output_proj` |
| 18 | `DM0.5` | Twin | `50 x 32` | 14 | 1024 | 10 | `_action_output_proj` |
| 18 | `DM0.5 / 5cd1873481` | Col. I/S/R | `50 x 32` | 16 | 1024 | 10 | `_action_output_proj` |
| 18 | `DM0.5 / 5cd1873481` | Col. M | `30 x 32` | 17 | 1024 | 10 | `_action_output_proj` |
| 19 | `Xiaomi-Robotics-0 / 50276c277f` | Dojo | `30 x 32` | 26 | 1024 | 5 | `action_output_layer` |
| 21 | `Evo-1 / randomly initialized action head` | Twin | `50 x 24` | 14 | 896 | 50 | `action_head.norm_out` |
| 22 | `RDT` | Dojo | `64 x 128` | 14 | 2048 | 5 | `model.final_layer.ffn_final` |
| 22 | `RDT / eb09036cc6` | Twin | `64 x 128` | 14 | 2048 | 5 | `model.final_layer.ffn_final` |
| 24 | `H-RDT / freshly initialized action I/O` | Dojo | `16 x 14` | 14 | 8704 | 5 | `model.action_decoder.ffn.fc2` |
| 25 | `GR00T N1.6` | Casa365 | `50 x 128` | 12 | 1536 | 4 | `action_head.model.proj_out_2` |
| 27 | `GR00T N1.5 / 869830fc74` | Casa365 | `16 x 32` | 12 | 1536 | 4 | `action_head.model.proj_out_2` |
| 28 | `GigaBrain-0.7 / 2936d6f263` | Twin | `50 x 32` | 14 | 1024 | 10 | `action_out_proj` |
| 28 | `GigaBrain-0.7 / 2936d6f263` | Col. I/S/R | `50 x 32` | 16 | 1024 | 10 | `action_out_proj` |
| 28 | `GigaBrain-0.7 / 2936d6f263` | Col. M | `30 x 32` | 17 | 1024 | 10 | `action_out_proj` |
| 30 | `RLDX-1 / 38fb9498af` | Casa365 | `16 x 64` | 12 | 1536 | 4 | `action_model.model.proj_out_2` |
| 31 | `LingBot-VLA-v2 / 11c703bf6a` | Twin | `50 x 55` | 14 | 768 | 10 | `model.action_out_proj` |
| 31 | `LingBot-VLA-v2 / 11c703bf6a` | Col. R | `50 x 55` | 16 | 768 | 10 | `model.action_out_proj` |
| 32 | `PRTS / c9b60a0b22 new action head` | Casa365 | `32 x 32` | 12 | 1024 | 5 | `dit_action_head.action_out_proj` |
| 34 | `ABot-M0 / c94a76bd1d` | Dojo, Twin | `16 x 14` | 14 | 768 | 4 | `action_model.model.proj_out_2` |
| 47 | `StarVLA-GR00T / ebb281ec70 new action head` | Dojo | `50 x 14` | 14 | 1024 | 4 | `action_model.action_decoder.layer2` |
| 50 | `Hy-Embodied-0.5-VLA / 3f53d1f8d2` | Dojo | `25 x 32` | 20 | 1024 | 10 | `model.action_out_proj` |
| 56 | `LingBot-VLA / 87712223fb` | Dojo | `50 x 75` | 14 | 768 | 10 | `model.action_out_proj` |

## Table S23: Seven Common RoboDojo and RoboTwin Base Models

| ID | Candidate | Dojo Progress | Twin Standard | Twin Randomized |
| ---: | --- | ---: | ---: | ---: |
| 1 | `pi0.5` | 11.44 | 70.66 | 46.00 |
| 2 | `X-VLA` | 10.13 | 67.96 | 20.95 |
| 4 | `pi0` | 3.48 | 46.42 | 16.34 |
| 8 | `InternVLA-A1` | 2.48 | 89.40 | 89.64 |
| 10 | `InternVLA-A1.5` | 11.15 | 93.30 | 93.00 |
| 22 | `RDT` | 0.51 | 34.50 | 13.72 |
| 34 | `ABot-M0` | 3.67 | 57.40 | 30.36 |

## Table S24: Cross-Benchmark Disagreement for Shared Base Models

| Source | Target | Spearman rho | RBO | Reversed Pairs | Top-Pick Regret (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dojo | Twin standard | 0.571 | 0.311 | 5 / 21 | 22.64 |
| Twin standard | Dojo | 0.571 | 0.311 | 5 / 21 | 0.29 |
| Dojo | Twin randomized | 0.536 | 0.311 | 6 / 21 | 47.00 |
| Twin randomized | Dojo | 0.536 | 0.311 | 6 / 21 | 0.29 |

## Table S25: Per-Candidate Simulation Scores (All 69 Configurations)

Candidates are ordered by decreasing mixed-observation `U` (`0%` first call) within each simulation setting.

| Setting | ID | Candidate | Mixed `U` | `S^2` | Downstream Score | Twin Randomized |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Dojo | 17 | `DM0.5-MEM` | 0.993999 | 0.305810 | 24.900 | -- |
| Dojo | 11 | `Galaxea G0.5` | 0.993115 | 0.320689 | 20.230 | -- |
| Dojo | 16 | `Xiaomi-Robotics-1` | 0.992407 | 0.267612 | 20.070 | -- |
| Dojo | 56 | `LingBot-VLA` | 0.975577 | 0.568681 | 5.500 | -- |
| Dojo | 19 | `Xiaomi-Robotics-0` | 0.964345 | 0.398266 | 6.930 | -- |
| Dojo | 3 | `MolmoAct2` | 0.958146 | 0.248280 | 8.990 | -- |
| Dojo | 50 | `Hy-Embodied-0.5-VLA` | 0.937002 | 0.492105 | 13.070 | -- |
| Dojo | 15 | `KinRT` | 0.927482 | 0.340985 | 13.020 | -- |
| Dojo | 14 | `Spatial Forcing` | 0.927471 | 0.348889 | 12.380 | -- |
| Dojo | 10 | `InternVLA-A1.5` | 0.926797 | 0.613841 | 11.150 | -- |
| Dojo | 1 | `pi0.5` | 0.924366 | 0.341257 | 11.440 | -- |
| Dojo | 8 | `InternVLA-A1` | 0.905190 | 0.346585 | 2.480 | -- |
| Dojo | 9 | `Galaxea G0` | 0.890424 | 0.495954 | 5.820 | -- |
| Dojo | 4 | `pi0` | 0.887842 | 0.544371 | 3.480 | -- |
| Dojo | 13 | `DM0` | 0.884494 | 0.276392 | 0.450 | -- |
| Dojo | 6 | `SmolVLA (single-task)` | 0.850328 | 0.283294 | 1.820 | -- |
| Dojo | 47 | `StarVLA-GR00T` | 0.840821 | 0.285409 | 8.250 | -- |
| Dojo | 24 | `H-RDT` | 0.763800 | 0.345194 | 0.670 | -- |
| Dojo | 22 | `RDT` | 0.604345 | 0.264086 | 0.510 | -- |
| Dojo | 5 | `GR00T N1.7` | 0.454360 | 0.322275 | 2.850 | -- |
| Dojo | 34 | `ABot-M0` | 0.387022 | 0.559540 | 3.670 | -- |
| Dojo | 12 | `GO-1` | 0.361428 | 0.316809 | 0.990 | -- |
| Twin | 18 | `DM0.5` | 0.992347 | 0.211938 | 93.600 | 93.300 |
| Twin | 28 | `GigaBrain-0.7` | 0.988516 | 0.520071 | 66.800 | 67.920 |
| Twin | 31 | `LingBot-VLA-v2` | 0.948679 | 0.369034 | 93.520 | 92.800 |
| Twin | 10 | `InternVLA-A1.5` | 0.931648 | 0.431882 | 93.300 | 93.000 |
| Twin | 1 | `pi0.5` | 0.913263 | 0.335314 | 70.660 | 46.000 |
| Twin | 8 | `InternVLA-A1` | 0.895761 | 0.362436 | 89.400 | 89.640 |
| Twin | 4 | `pi0` | 0.875078 | 0.305496 | 46.420 | 16.340 |
| Twin | 21 | `Evo-1` | 0.841660 | 0.309601 | 63.840 | 12.600 |
| Twin | 2 | `X-VLA` | 0.699363 | 0.361161 | 67.960 | 20.950 |
| Twin | 34 | `ABot-M0` | 0.593330 | 0.472504 | 57.400 | 30.360 |
| Twin | 22 | `RDT` | 0.543849 | 0.260147 | 34.500 | 13.720 |
| Casa365 | 16 | `Xiaomi-Robotics-1` | 0.978311 | 0.977546 | 57.400 | -- |
| Casa365 | 30 | `RLDX-1` | 0.943563 | 0.997027 | 36.000 | -- |
| Casa365 | 4 | `pi0` | 0.914325 | 0.963879 | 14.800 | -- |
| Casa365 | 32 | `PRTS` | 0.907750 | 1.034470 | 39.600 | -- |
| Casa365 | 1 | `pi0.5` | 0.897945 | 1.078056 | 16.900 | -- |
| Casa365 | 27 | `GR00T N1.5` | 0.897852 | 0.960520 | 23.900 | -- |
| Casa365 | 25 | `GR00T N1.6` | 0.728491 | 1.116601 | 21.900 | -- |
| Coliseum I | 28 | `GigaBrain-0.7` | 0.995591 | 1.034748 | 81.661 | -- |
| Coliseum I | 16 | `Xiaomi-Robotics-1` | 0.975934 | 1.165473 | 76.971 | -- |
| Coliseum I | 18 | `DM0.5` | 0.961607 | 1.171997 | 84.435 | -- |
| Coliseum I | 10 | `InternVLA-A1.5` | 0.949647 | 1.212116 | 65.000 | -- |
| Coliseum I | 1 | `pi0.5` | 0.944331 | 1.127924 | 74.600 | -- |
| Coliseum I | 4 | `pi0` | 0.854339 | 1.106776 | 36.800 | -- |
| Coliseum I | 5 | `GR00T N1.7` | 0.373811 | 1.100074 | 64.600 | -- |
| Coliseum M | 28 | `GigaBrain-0.7` | 0.994414 | 1.377201 | 63.199 | -- |
| Coliseum M | 18 | `DM0.5` | 0.969478 | 1.043737 | 63.699 | -- |
| Coliseum M | 16 | `Xiaomi-Robotics-1` | 0.956809 | 0.917488 | 60.133 | -- |
| Coliseum M | 10 | `InternVLA-A1.5` | 0.956259 | 1.030481 | 37.000 | -- |
| Coliseum M | 1 | `pi0.5` | 0.950747 | 1.130674 | 58.200 | -- |
| Coliseum M | 4 | `pi0` | 0.904676 | 1.238894 | 34.700 | -- |
| Coliseum M | 5 | `GR00T N1.7` | 0.452952 | 1.092316 | 43.800 | -- |
| Coliseum S | 28 | `GigaBrain-0.7` | 0.992723 | 0.963276 | 47.289 | -- |
| Coliseum S | 16 | `Xiaomi-Robotics-1` | 0.963362 | 1.045150 | 34.580 | -- |
| Coliseum S | 18 | `DM0.5` | 0.961404 | 0.892024 | 61.456 | -- |
| Coliseum S | 10 | `InternVLA-A1.5` | 0.949811 | 1.620345 | 27.400 | -- |
| Coliseum S | 1 | `pi0.5` | 0.945203 | 1.254619 | 35.600 | -- |
| Coliseum S | 4 | `pi0` | 0.874770 | 1.493176 | 13.000 | -- |
| Coliseum S | 5 | `GR00T N1.7` | 0.406344 | 1.036481 | 24.900 | -- |
| Coliseum R | 28 | `GigaBrain-0.7` | 0.997422 | 1.034748 | 67.996 | -- |
| Coliseum R | 31 | `LingBot-VLA-v2` | 0.979485 | 1.017561 | 63.300 | -- |
| Coliseum R | 4 | `pi0` | 0.965084 | 1.106776 | 31.300 | -- |
| Coliseum R | 16 | `Xiaomi-Robotics-1` | 0.964754 | 1.165473 | 65.816 | -- |
| Coliseum R | 18 | `DM0.5` | 0.961594 | 1.171997 | 73.435 | -- |
| Coliseum R | 1 | `pi0.5` | 0.952532 | 1.127924 | 61.300 | -- |
| Coliseum R | 10 | `InternVLA-A1.5` | 0.952256 | 1.184128 | 57.500 | -- |
| Coliseum R | 5 | `GR00T N1.7` | 0.404049 | 1.100074 | 53.800 | -- |

## Table S27: Candidate IDs for Readout-Depth and Subpool Comparisons

| Setting | Pool Size | Candidate IDs |
| --- | ---: | --- |
| Dojo | 20 | `1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 22, 24, 29, 34` |
| Twin standard | 16 | `1, 2, 4, 5, 8, 9, 10, 11, 14, 18, 21, 28, 29, 31, 34, 35` |
| Casa365 | 12 | `1, 4, 16, 25, 27, 29, 30, 32, 33, 35, 36, 37` |

*Depth-only IDs*: `29: OpenWAM`, `33: ABot-M0.5`, `35: LoopWAM`, `36: PatchWAM`, `37: GigaWorld-0`.

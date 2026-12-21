# Configuration guide

Start with the [model index](../src/native_backends/README.md) to find the model ID and benchmark. Look up that pair in [model_registry.json](model_registry.json). For RoboColiseum, also match `board`.

| To find | Open |
| --- | --- |
| QH Align, S², seeds and selection rules | [Simulation protocol](simulation_protocol.json) |
| Checkpoint, sampler, noise shape and readout layer | [Model registry](model_registry.json) and its per-benchmark `native_settings` |
| Weights, upstream code and processors | [Native assets](native_assets.json) · [π model paths](pi_series_model_paths.json) |
| Demonstrations and archive offsets | [Benchmark datasets](benchmark_datasets.json) · [Coliseum byte ranges](coliseum_ranges.json) |
| Panels, frames and noise pairing | [Capture bindings](capture_bindings.json) · [Observations](observations.json) · [Latin permutations](latin.json) |
| Paper replay inputs | [Candidate scores and ablations](frozen_simulation_tables.json) · [Table 5 masks](frozen_external_masks.json) |

## Trace a grid

For SmolVLA on RoboDojo, follow [`model_grids`](../src/historical_settings.py) through these keys.

1. Find `robodojo_all_m06` → `grids` → `B0_g00` in [capture bindings](capture_bindings.json).
2. In [observations](observations.json), select `dojo_readout_fix`, `panel_id=B0` and `grid_id=0`. Read `observation_slot` 0–15 in order.
3. Look up `frozen_latin_seed` (`613002`) under `dojo_readout_fix` in [Latin permutations](latin.json) for the observation and noise orders.

## Native preprocessing files

| Benchmark | Profiles and statistics |
| --- | --- |
| RoboDojo | [π0.5](native/dojo/delivery/m01.json) · [π0](native/dojo/delivery/m04.json) · [GR00T](native/dojo/delivery/eval_config_m05_s2__statistics_json.json) · [SmolVLA](native/inputs/manifest/dojo_smol_processors.json) · [GO-1](native/dojo/delivery/m12.json) · [Hy-Embodied](native/inputs/hy_norm.json) · [StarVLA](native/inputs/dojo/starvla_profiles/groot/dataset_statistics.json) · [More Dojo profiles](native/dojo/delivery/) |
| RoboTwin | [π series](native/inputs/pi_twin_norm/norm_stats.json) · [InternVLA-A1](native/inputs/twin_sources/target_configs/m08/stats.json) · [A1.5](native/inputs/twin_sources/target_configs/m10/stats.json) · [DM0.5](native/generation/models/dm05_rt_recipe/norm_stats.json) · [Evo-1](native/generation/models/evo_recipe/norm_stats.json) · [GigaBrain](native/paired/models/gigabrain07_twin_recipe/norm_stats.json) · [ABot](native/paired/models/abot_twin_recipe/dataset_statistics.json) |
| RoboCasa365 | [XR-1](native/generation/models/xr1_rc_recipe/preprocessor_config.json) · [GR00T N1.6](native/generation/models/groot16_rc_recipe/checkpoint-120000/statistics.json) · [GR00T N1.5](native/paired/models/groot15_rc_recipe/experiment_cfg/metadata.json) · [RLDX](native/paired/models/rldx_rc365_recipe/statistics.json) · [PRTS](native/paired/models/prts_rc365_recipe/statistics.json) |
| RoboColiseum | [Board profiles](native/inputs/manifest/coliseum_additional_profiles.json) · [InternVLA and XR-1](native/inputs/profiles/) · [DM0.5](native/inputs/coliseum_dm05_norm/) · [GigaBrain](native/coliseum/models/) · [LingBot](native/inputs/coliseum_lingbot_profile/instruction/norm_stats.json) · [π and GR00T](native/paired/models/) |

[Capture commands](../docs/NATIVE_CAPTURE_GUIDE.md) · [Reading guide](../README.md#reading-guide)

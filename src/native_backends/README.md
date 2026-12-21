# Model adapters

Find a model ID, then open its benchmark link. The [registry](../../configs/model_registry.json) lists checkpoints, readout layers and `native_factory` for each setting. The [configuration index](../../configs/README.md) links to preprocessing files.

**Coliseum** covers all four boards unless the link names specific boards. **Base** selects the [PyTorch environment](../../envs/environment_pytorch_capture.yml) with its default dependencies.

| ID | Policy | Adapter by benchmark | Dependency overlay |
| ---: | --- | --- | --- |
| 1 | pi0.5 | [Dojo](v6_12/pi.py) · [Twin](v6_13_add/twin_pi.py) · [Casa365](v6_12/generation_target/rc365.py) · [Coliseum](v6_13/coliseum_pi.py) | Base |
| 2 | X-VLA | [Twin](v6_12/xvla.py) | [xvla_py312_overlay](../../envs/overlays/xvla_py312_overlay.txt) |
| 3 | MolmoAct2 | [Dojo](v6_12/m03.py) | Base |
| 4 | pi0 | [Dojo](v6_12/pi.py) · [Twin](v6_13_add/twin_pi.py) · [Casa365](v6_12/generation_target/rc365.py) · [Coliseum instruction, spatial, robust](v6_13/coliseum_pi.py) · [Coliseum manip](v6_12_add/pi.py) | Base |
| 5 | GR00T N1.7 | [Dojo](v6_12/groot.py) · [Coliseum](v6_13/new_models/gr17_coliseum.py) | [groot17_deps](../../envs/overlays/groot17_deps.txt) |
| 6 | SmolVLA (single-task) | [Dojo](v6_13_add/dojo_smol.py) | [smol_deps](../../envs/overlays/smol_deps.txt) · [xvla_py312_overlay](../../envs/overlays/xvla_py312_overlay.txt) |
| 8 | InternVLA-A1 | [Dojo](v6_12/intern_a1.py) · [Twin](v6_13_add/twin_intern.py) | [intern_a1_deps](../../envs/overlays/intern_a1_deps.txt) |
| 9 | Galaxea G0 | [Dojo](v6_12/galaxea_g0.py) | [g05_deps](../../envs/overlays/g05_deps.txt) |
| 10 | InternVLA-A1.5 | [Dojo](v6_12/intern_a15.py) · [Twin](v6_13_add/twin_intern.py) · [Coliseum](v6_13/coliseum_a15.py) | [intern15_deps](../../envs/overlays/intern15_deps.txt) |
| 11 | Galaxea G0.5 | [Dojo](v6_12/g05.py) | [g05_deps](../../envs/overlays/g05_deps.txt) |
| 12 | GO-1 | [Dojo](v6_12/go1.py) | [go1_deps](../../envs/overlays/go1_deps.txt) |
| 13 | DM0 | [Dojo](v6_12/dm0.py) | [dm0_deps](../../envs/overlays/dm0_deps.txt) |
| 14 | Spatial Forcing | [Dojo](v6_12/pi_specialized.py) | [jax311_cuda12_overlay](../../envs/overlays/jax311_cuda12_overlay.txt) |
| 15 | KinRT | [Dojo](v6_12/pi_specialized.py) | [jax311_cuda12_overlay](../../envs/overlays/jax311_cuda12_overlay.txt) |
| 16 | Xiaomi-Robotics-1 | [Dojo](v6_13_add/dojo_xr_input_revision.py) · [Casa365](v6_12/generation_target/xr1_rc.py) · [Coliseum instruction](v6_13_add/coliseum_xr1_instruction.py) · [Coliseum manip, spatial, robust](v6_13_add/coliseum_xr1.py) | [xr1_deps](../../envs/overlays/xr1_deps.txt) |
| 17 | DM0.5-MEM | [Dojo](v6_12/generation_target/dm05.py) | [dm05_deps](../../envs/overlays/dm05_deps.txt) |
| 18 | DM0.5 | [Twin](v6_12/generation_target/dm05.py) · [Coliseum](v6_13_add/coliseum_dm05.py) | [dm05_deps](../../envs/overlays/dm05_deps.txt) |
| 19 | Xiaomi-Robotics-0 | [Dojo](v6_13_add/dojo_xr_input_revision.py) | [xr1_deps](../../envs/overlays/xr1_deps.txt) |
| 21 | Evo-1 | [Twin](v6_12/generation_target/evo.py) | [go1_deps](../../envs/overlays/go1_deps.txt) |
| 22 | RDT | [Dojo](v6_12/generation_target/rdt.py) · [Twin](v6_13_add/twin_rdt.py) | [rdt_deps](../../envs/overlays/rdt_deps.txt) |
| 24 | H-RDT | [Dojo](v6_12/generation_target/hrdt.py) | [rdt_deps](../../envs/overlays/rdt_deps.txt) |
| 25 | GR00T N1.6 | [Casa365](v6_12/generation_target/groot16.py) | [groot16_deps](../../envs/overlays/groot16_deps.txt) |
| 27 | GR00T N1.5 | [Casa365](v6_13/new_models/groot15.py) | [groot15_deps](../../envs/overlays/groot15_deps.txt) |
| 28 | GigaBrain-0.7 | [Twin](v6_13/new_models/gigabrain07.py) · [Coliseum](v6_12_add/gigabrain.py) | [gigaworld_deps](../../envs/overlays/gigaworld_deps.txt) |
| 30 | RLDX-1 | [Casa365](v6_13/new_models/rldx1.py) | [newfamily_deps](../../envs/overlays/newfamily_deps.txt) |
| 31 | LingBot-VLA-v2 | [Twin](v6_13/new_models/lingbotv2.py) · [Coliseum robust](v6_13_add/coliseum_lingbot.py) | [lingbot_deps](../../envs/overlays/lingbot_deps.txt) |
| 32 | PRTS | [Casa365](v6_13/new_models/prts.py) | [prts_deps](../../envs/overlays/prts_deps.txt) |
| 34 | ABot-M0 | [Dojo](v6_13/new_models/abotm0.py) · [Twin](v6_13/new_models/abotm0.py) | [newfamily_deps](../../envs/overlays/newfamily_deps.txt) |
| 47 | StarVLA-GR00T | [Dojo](v6_13_add/dojo_starvla.py) | [lingbot_deps](../../envs/overlays/lingbot_deps.txt) |
| 50 | Hy-Embodied-0.5-VLA | [Dojo](v6_13_add/dojo_hy.py) | [newfamily_deps](../../envs/overlays/newfamily_deps.txt) |
| 56 | LingBot-VLA | [Dojo](v6_13_add/dojo_lingbot.py) | [lingbot_deps](../../envs/overlays/lingbot_deps.txt) |

## Shared code

- [Capture loop](../native_capture.py) → [shared runtime](v6_12/physical_change/runtime.py) → [policy loaders](v6_12/triangle/runtime.py) → [Q/H hooks](v6_12/generation_target/native_capture.py)
- [S² readout](v6_13_add/s2_readout.py) → [PyTorch feature readers](v6_13_add/s2_readout_torch.py) → [S² score](../baselines/s2_metric.py)
- [Coliseum reset preparation](../../scripts/prepare_coliseum_resets.py) → [scene replay](resets/scene_replay.py) → [observation rendering](resets/render_observations.py)

[Capture commands](../../docs/NATIVE_CAPTURE_GUIDE.md) · [Reading guide](../../README.md#reading-guide)

# Simulation capture from public checkpoints

[Model index](../src/native_backends/README.md) · [Setup](#prepare-the-environment) · [SmolVLA example](#capture-one-model) · [Coliseum robust](#robocoliseum-robust) · [Outputs](#inspect-results-or-score-a-saved-capture)

Run from the repository root on Linux. The installer links the [preprocessing files](../configs/README.md#native-preprocessing-files) into the data directory. Keep the checkout in place.

## Inspect a configuration

Inspect settings and queries with the Python standard library.

```bash
python scripts/capture_qh_align.py --model-id 6 --benchmark robodojo --mode inspect
python scripts/capture_s2_baseline.py --model-id 6 --benchmark robodojo --inspect-settings
python scripts/capture_qh_align.py --benchmark robocoliseum --board manip --panel B0 --list-queries
```

Choose a model in the [registry](../configs/model_registry.json). Benchmark entries override the parent checkpoint fields. Use the same model, benchmark and board for preparation and both captures.

| Benchmark | Board argument | Q/H grids per panel | S² windows per panel |
| --- | --- | ---: | ---: |
| robodojo | omit | 3 | 48 |
| robotwin | omit | 4 | 64 |
| robocasa365 | omit | 1 | 16 |
| robocoliseum | --board instruction | 1 | 16 |
| robocoliseum | --board manip | 1 | 16 |
| robocoliseum | --board spatial | 1 | 16 |
| robocoliseum | --board robust | 6 | 16 |

## Prepare the environment

Capture uses Conda and one NVIDIA GPU. Run setup once and set the paths in each shell. Use an absolute path on your data disk.

```bash
export QH_ALIGN_DATA_ROOT="/data/qh-align"
export QH_ALIGN_OUTPUT_ROOT="$QH_ALIGN_DATA_ROOT/results"
export PIP_CACHE_DIR="$QH_ALIGN_DATA_ROOT/cache/pip"
export HF_HOME="$QH_ALIGN_DATA_ROOT/cache/huggingface"
bash envs/setup_native_capture_envs.sh
PT="$QH_ALIGN_DATA_ROOT/envs/qh_align_pytorch_capture/bin/python"
JAX="$QH_ALIGN_DATA_ROOT/envs/qh_align_jax_capture/bin/python"
```

Use the PyTorch interpreter for asset preparation. For capture use the JAX interpreter for model IDs 14 and 15 and the PyTorch interpreter for the other IDs. Allow access to the upstream repositories listed in [native_assets.json](../configs/native_assets.json). For gated Hugging Face assets, accept the publisher's terms and set `HF_TOKEN` in the shell. The installer sends the token only to huggingface.co.

## Capture one model

The example runs SmolVLA on RoboDojo. The preparation command downloads the registered base, its public processor files, the model implementation and the selected demonstrations. It skips files already present. Check the available GPU memory before choosing one idle device. The example uses device 0.

```bash
ARGS=(--benchmark robodojo --model-id 6)
"$PT" scripts/prepare_native_assets.py "${ARGS[@]}"
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
scripts/with_nvidia_egl.sh "$PT" scripts/capture_qh_align.py "${ARGS[@]}" --mode first_step
scripts/with_nvidia_egl.sh "$PT" scripts/capture_s2_baseline.py "${ARGS[@]}"
```

The default runs both B0 and B1. To reproduce the five positions in the call sweep, use the following command. The 0% position is the first native call. Repeated positions on a short sampler reuse the same call.

```bash
scripts/with_nvidia_egl.sh "$PT" scripts/capture_qh_align.py "${ARGS[@]}" --mode five_call
```

For one panel, add `--panel B0` to preparation and capture. Add `--grid 0` to the Q/H command for the first grid. S² uses all windows in the panel.

## Asset layout and inputs

| Directory under QH_ALIGN_DATA_ROOT | Contents |
| --- | --- |
| models | One directory per asset_key. The Casa365 π checkpoints have their own keys. |
| native | Linked weights, linked profiles and pinned policy code trees |
| datasets/robodojo | Source HDF5 files under the recorded source_path |
| datasets/robotwin | The selected HDF5 members of the clean demonstration ZIPs |
| datasets/robocasa365 | One directory per task containing LeRobot data and video chunks |
| datasets/robocoliseum | G2 demonstration directories and a separate observations directory for reset requests |

Use `--only model` or `--only data` to prepare each separately. [Observations](../configs/observations.json) specify frame offsets, task text, source records and the order of each 16-window grid. [Coliseum ranges](../configs/coliseum_ranges.json) give the byte offsets in the public TAR streams. [Capture bindings](../configs/capture_bindings.json) connect the model configurations to their grids. Q/H uses the [frozen Latin permutations](../configs/latin.json).

The model receives the current observation, task and required history. The Q/H sampler keeps its native step count, checks the complete noise bundle across observations and takes the action component, times and channels specified by the registry. The selected H readout retains the first four action positions. Each grid score averages its 16 mixed-observation CKA blocks. Panels average their grids equally. The final score averages the two panels equally.

For S² each native sensory reader pools its registered observation tokens. The reference uses the next seven recorded end-effector states, with position in metres, relative rotation angle and the recorded gripper coordinate. The scorer computes symmetric2 DTW and directed shared-neighbor alignment at k = 10.

## RoboColiseum robust

For Q/H this board uses static camera requests before the first physics step. For S² the same robust policy uses recorded instruction demonstrations with future trajectories. Prepare the model and the S² references together.

```bash
ARGS=(--benchmark robocoliseum --board robust --model-id 1)
"$PT" scripts/prepare_native_assets.py "${ARGS[@]}" --s2
scripts/with_nvidia_egl.sh "$PT" scripts/capture_s2_baseline.py "${ARGS[@]}"
```

Rebuild the 192 Q/H requests once for the board. The USD stage uses the PyTorch host. Run Blender in the separate Python 3.11 environment so its USD libraries stay isolated. Use one idle CUDA device with NVIDIA EGL. The renderer selects CUDA Cycles, 256 samples per pixel and three source cameras. Completed requests are reused.

```bash
"$PT" -m pip install usd-core
"$JAX" -m venv "$QH_ALIGN_DATA_ROOT/envs/blender"
BLENDER="$QH_ALIGN_DATA_ROOT/envs/blender/bin/python"
"$BLENDER" -m pip install 'bpy==4.2.0'
"$PT" scripts/prepare_coliseum_resets.py assets
scripts/with_nvidia_egl.sh "$PT" scripts/prepare_coliseum_resets.py compose
scripts/with_nvidia_egl.sh "$BLENDER" scripts/prepare_coliseum_resets.py render
scripts/with_nvidia_egl.sh "$PT" scripts/prepare_coliseum_resets.py pack
"$PT" scripts/prepare_native_assets.py "${ARGS[@]}" --only data
scripts/with_nvidia_egl.sh "$PT" scripts/capture_qh_align.py "${ARGS[@]}"
```

## Inspect results or score a saved capture

Open the summary under `QH_ALIGN_OUTPUT_ROOT` for the selected `capture_id`.

| Score | Summary | Field |
| --- | --- | --- |
| QH Align | `qh/<capture_id>/both_first_step.json` | `value` |
| Five-call sweep | `qh/<capture_id>/both_five_call.json` | `by_position` |
| S² | `s2/<capture_id>/both_s2.json` | `value` |

Q/H files hold Q of shape [16, 4, scored_channels], H of shape [16, 16, 4, hidden_width], H_by_call and the full native noise draws. S² files hold sensory_Z and ee_position, ee_rotation and ee_gripper. Files include the checkpoint revision, panel and ordered observation identities. For tensor files without embedded metadata, pass the matching panel and grid explicitly and preserve the published observation order. The following commands rescore the saved SmolVLA example.

```bash
ARGS=(--model-id 6 --benchmark robodojo --panel B0)
"$PT" scripts/capture_qh_align.py "${ARGS[@]}" --grid 0 \
  --qh-tensors "$QH_ALIGN_OUTPUT_ROOT/qh/robodojo_all_m06/B0_g00_first_step.pt"
"$PT" scripts/capture_s2_baseline.py "${ARGS[@]}" \
  --features-pt "$QH_ALIGN_OUTPUT_ROOT/s2/robodojo_all_m06/B0_features.pt"
```

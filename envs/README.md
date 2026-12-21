# Environments

Set `QH_ALIGN_DATA_ROOT` to a directory on your data disk. Run the setup commands from the repository root.

| Task | Setup | Dependencies |
| --- | --- | --- |
| Replay tables and figures | [Offline setup](setup_offline_env.sh) | [Python packages](requirements_offline_replay.txt) · [Conda environment](environment_offline_replay.yml) |
| Prepare all assets and capture with PyTorch | [Native setup](setup_native_capture_envs.sh) | [PyTorch](environment_pytorch_capture.yml) |
| Capture models 14 and 15 | Same native setup | [JAX](environment_jax_capture.yml) |

Native setup installs both capture environments. The [model index](../src/native_backends/README.md) links each policy to its dependency overlay. Run GPU capture through [NVIDIA EGL](../scripts/with_nvidia_egl.sh).

[Replay commands](../README.md#replay-the-main-results) · [Capture commands](../docs/NATIVE_CAPTURE_GUIDE.md#prepare-the-environment)

#!/usr/bin/env bash
# Configure GPU EGL rendering for MuJoCo / PyOpenGL simulation workloads.
#
# Requires GPU EGL rather than CPU software rendering (OSMesa, llvmpipe,
# softpipe). By default, this wrapper uses the host NVIDIA EGL / Conda libegl
# stack. On systems without host-installed libEGL_nvidia.so, set
# QH_ALIGN_EGL_RUNTIME_ROOT to a user-space
# NVIDIA GLVND/EGL runtime bundle.
set -euo pipefail

case "${PYOPENGL_PLATFORM:-egl}" in
    [Ee][Gg][Ll]) ;;
    *)
        printf '%s\n' "ERROR: PYOPENGL_PLATFORM must be unset or 'egl'." >&2
        exit 2
        ;;
esac

case "${MUJOCO_GL:-egl}" in
    [Ee][Gg][Ll]) ;;
    *)
        printf '%s\n' "ERROR: MUJOCO_GL must be unset or 'egl'." >&2
        exit 2
        ;;
esac

runtime_root="${QH_ALIGN_EGL_RUNTIME_ROOT:-}"
if [[ -n "$runtime_root" ]]; then
    runtime_root=$(readlink -f -- "$runtime_root")
    if [[ -f "$runtime_root/egl_vendor.d/10_nvidia.json" ]]; then
        export __EGL_VENDOR_LIBRARY_FILENAMES="$runtime_root/egl_vendor.d/10_nvidia.json"
    fi
    egl_lib_dir="$runtime_root/lib64"
    if [[ ! -d "$egl_lib_dir" ]]; then
        egl_lib_dir="$runtime_root/lib"
    fi
    if [[ -d "$egl_lib_dir" ]]; then
        export LD_LIBRARY_PATH="$egl_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

exec "$@"

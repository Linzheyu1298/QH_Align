#!/usr/bin/env bash
# Environment setup: PyTorch 3.12 capture host, JAX 3.11 capture host, and 21 lightweight overlays.
# Configures GPU EGL rendering and stores environments and overlays under QH_ALIGN_DATA_ROOT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${QH_ALIGN_DATA_ROOT:-${REPO_ROOT}/local_data}"
PT_ENV="${QH_ALIGN_PYTORCH_ENV_PREFIX:-${DATA_ROOT}/envs/qh_align_pytorch_capture}"
JAX_ENV="${QH_ALIGN_JAX_ENV_PREFIX:-${DATA_ROOT}/envs/qh_align_jax_capture}"
OVERLAYS_DIR="${QH_ALIGN_OVERLAYS_ROOT:-${DATA_ROOT}/overlays}"
PIP_CACHE="${QH_ALIGN_CACHE_ROOT:-${DATA_ROOT}/cache}/pip"
export PIP_CACHE_DIR="$PIP_CACHE"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${DATA_ROOT}/cache/conda}"

mkdir -p "$(dirname "${PT_ENV}")" "${OVERLAYS_DIR}" "${PIP_CACHE}"

echo "[QH Align] Building PyTorch 3.12 capture host at: ${PT_ENV}"
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  conda env create -y -p "${PT_ENV}" -f "${SCRIPT_DIR}/environment_pytorch_capture.yml" || \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  conda env update -p "${PT_ENV}" -f "${SCRIPT_DIR}/environment_pytorch_capture.yml"

echo "[QH Align] Building JAX 3.11 capture host at: ${JAX_ENV} (for IDs 14 & 15)"
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  conda env create -y -p "${JAX_ENV}" -f "${SCRIPT_DIR}/environment_jax_capture.yml" || \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  conda env update -p "${JAX_ENV}" -f "${SCRIPT_DIR}/environment_jax_capture.yml"

echo "[QH Align] Installing lightweight per-model PYTHONPATH overlays into: ${OVERLAYS_DIR}"
for req in "${SCRIPT_DIR}/overlays/"*.txt; do
  name="$(basename "${req}" .txt)"
  target="${OVERLAYS_DIR}/${name}"
  mkdir -p "${target}"
  py_bin="${PT_ENV}/bin/pip"
  if [ "${name}" = "jax311_cuda12_overlay" ]; then
    py_bin="${JAX_ENV}/bin/pip"
  fi
  echo "  -> overlay: ${name}"
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    PIP_CACHE_DIR="${PIP_CACHE}" \
    "${py_bin}" install --no-deps --upgrade --target "${target}" -r "${req}"
done

echo ""
echo "[QH Align] Capture environments and 21 overlays ready."
echo "Run simulation/capture with GPU EGL:"
echo "  scripts/with_nvidia_egl.sh ${PT_ENV}/bin/python scripts/capture_qh_align.py --model-id 1 --benchmark robodojo --mode inspect"

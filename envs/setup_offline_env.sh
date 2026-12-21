#!/usr/bin/env bash
# Environment setup for offline simulation table and figure reproduction.
# Stores the Conda environment prefix and pip cache on a data disk when QH_ALIGN_DATA_ROOT is set.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${QH_ALIGN_DATA_ROOT:-${REPO_ROOT}/local_data}"
ENV_PREFIX="${QH_ALIGN_OFFLINE_ENV_PREFIX:-${DATA_ROOT}/envs/qh_align_offline}"
PIP_CACHE="${QH_ALIGN_CACHE_ROOT:-${DATA_ROOT}/cache}/pip"

mkdir -p "$(dirname "${ENV_PREFIX}")" "${PIP_CACHE}"

echo "[QH Align] Creating offline replay environment at: ${ENV_PREFIX}"
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  conda create -y -p "${ENV_PREFIX}" python=3.12 pip setuptools wheel

echo "[QH Align] Installing pinned PyTorch CUDA & analysis dependencies..."
PIP_INDEX_OPT=()
if [ -n "${QH_ALIGN_PIP_INDEX_URL:-}" ]; then
  PIP_INDEX_OPT=(-i "${QH_ALIGN_PIP_INDEX_URL}")
fi

env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  PIP_CACHE_DIR="${PIP_CACHE}" \
  "${ENV_PREFIX}/bin/pip" install --no-cache-dir "${PIP_INDEX_OPT[@]}" \
  -r "${SCRIPT_DIR}/requirements_offline_replay.txt"

echo "[QH Align] Installing repository in editable mode (no build isolation)..."
"${ENV_PREFIX}/bin/pip" install --no-build-isolation --no-deps -e "${REPO_ROOT}"

echo ""
echo "[QH Align] Offline environment ready at: ${ENV_PREFIX}"
echo "Recompute the main-paper simulation tables:"
echo "  PYTHONPATH=src ${ENV_PREFIX}/bin/python scripts/reproduce_simulation_tables.py"
echo "Generate simulation figures (Main Fig. 3 & Fig. 6):"
echo "  PYTHONPATH=src ${ENV_PREFIX}/bin/python scripts/plot_simulation_figures.py"

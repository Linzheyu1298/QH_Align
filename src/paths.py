"""Environment-variable path resolution for QH Align."""
from __future__ import annotations

import os
from pathlib import Path

import torch

# src/paths.py -> repository root is parent of src/
REPO_ROOT = Path(os.environ.get("QH_ALIGN_REPO_ROOT", str(Path(__file__).resolve().parents[1])))
CONFIG_ROOT = Path(os.environ.get("QH_ALIGN_CONFIG_ROOT", str(REPO_ROOT / "configs")))
BENCHMARKS_DATA_ROOT = Path(
    os.environ.get("QH_ALIGN_BENCHMARKS_DATA_ROOT", str(REPO_ROOT / "data" / "benchmarks"))
)
REFERENCE_TABLES_ROOT = Path(
    os.environ.get("QH_ALIGN_REFERENCE_TABLES_ROOT", str(REPO_ROOT / "data" / "reference_tables"))
)

# Large model weights, datasets, caches, and outputs belong on a dedicated data disk.
DATA_ROOT = Path(os.environ.get("QH_ALIGN_DATA_ROOT", str(REPO_ROOT / "local_data")))
OUTPUT_ROOT = Path(os.environ.get("QH_ALIGN_OUTPUT_ROOT", str(REPO_ROOT / "outputs")))
CACHE_ROOT = Path(os.environ.get("QH_ALIGN_CACHE_ROOT", str(DATA_ROOT / "cache")))
TMP_ROOT = Path(os.environ.get("QH_ALIGN_TMP_ROOT", str(DATA_ROOT / "tmp")))
MODELS_ROOT = Path(os.environ.get("QH_ALIGN_MODELS_ROOT", str(DATA_ROOT / "models")))
DATASETS_ROOT = Path(os.environ.get("QH_ALIGN_DATASETS_ROOT", str(DATA_ROOT / "datasets")))
OVERLAYS_ROOT = Path(os.environ.get("QH_ALIGN_OVERLAYS_ROOT", str(DATA_ROOT / "overlays")))
SHM_ROOT = Path(os.environ.get("QH_ALIGN_SHM_ROOT", "/dev/shm/qh_align"))


def resolve_benchmark_data(name: str, fallback: Path | None = None) -> Path:
    """Resolve a structured JSON benchmark dataset from BENCHMARKS_DATA_ROOT or an optional fallback."""
    candidate = BENCHMARKS_DATA_ROOT / name
    if candidate.exists():
        return candidate
    if fallback is not None:
        return fallback
    return candidate


def resolve_config(name: str) -> Path:
    """Resolve a JSON configuration file from CONFIG_ROOT."""
    return CONFIG_ROOT / name


def default_device(requested: str | None = None) -> torch.device:
    """Select CUDA when available unless CPU is explicitly requested."""
    if requested is not None:
        dev = torch.device(requested)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return dev
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

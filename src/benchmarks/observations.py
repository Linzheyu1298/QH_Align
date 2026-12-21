"""Simulation episode observation loader and GPU EGL setup for native capture."""
from __future__ import annotations

import io
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import torch

from paths import CACHE_ROOT, resolve_benchmark_data


def ensure_gpu_egl_environment() -> None:
    """Configure GPU EGL rendering for MuJoCo and PyOpenGL."""
    for var in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
        val = os.environ.get(var, "").lower()
        if "osmesa" in val or val == "glfw":
            raise RuntimeError(f"Unsupported rendering backend {var}={val!r}; use GPU EGL.")
        os.environ[var] = "egl"


@dataclass
class ObservationItem:
    """Normalized observation bundle passed to VLA models."""

    benchmark: str
    board: str | None
    panel_id: str
    observation_id: str
    task_id: str
    instruction: str
    images: dict[str, torch.Tensor]
    state: torch.Tensor
    metadata: dict[str, Any]


class DirectFirstRangeReader:
    """File-like HTTP Range reader with direct and mirror transports."""

    def __init__(self, url: str, block_bytes: int = 256 << 10) -> None:
        self.source_url = url
        self.block_bytes = block_bytes
        self.pos = 0
        self.network_bytes = 0
        self.requests = 0
        self._length: int | None = None
        self._mirror_url = self._alternate_url(url)

    @staticmethod
    def _alternate_url(url: str) -> str:
        parts = urlsplit(url)
        if parts.hostname == "huggingface.co":
            return urlunsplit(parts._replace(netloc="hf-mirror.com"))
        if parts.hostname == "hf-mirror.com":
            return urlunsplit(parts._replace(netloc="huggingface.co"))
        return url

    def _opener(self, bypass_proxy: bool) -> urllib.request.OpenerDirector:
        if bypass_proxy:
            return urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener()

    def _fetch_range(self, start: int, end: int) -> bytes:
        attempts = [
            (self._mirror_url, True),
            (self.source_url, True),
            (self.source_url, False),
        ]
        last_err: Exception | None = None
        for idx, (url, bypass_proxy) in enumerate(attempts):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                opener = self._opener(bypass_proxy)
                with opener.open(req, timeout=60) as resp:
                    body = resp.read()
                    content_range = resp.headers.get("Content-Range", "")
                    if "/" in content_range:
                        total_str = content_range.rsplit("/", 1)[-1]
                        if total_str.isdigit():
                            self._length = int(total_str)
                    self.network_bytes += len(body)
                    self.requests += 1
                    return body
            except Exception as exc:
                last_err = exc
                time.sleep(0.25 * (idx + 1))
        raise RuntimeError(f"Range fetch failed for {self.source_url}: {last_err}")

    def read(self, size: int = -1) -> bytes:
        if size <= 0:
            raise ValueError("DirectFirstRangeReader requires explicit positive read size.")
        body = self._fetch_range(self.pos, self.pos + size - 1)
        self.pos += len(body)
        return body

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            if self._length is None:
                self._fetch_range(0, 0)
            self.pos = int(self._length or 0) + offset
        return self.pos

    def tell(self) -> int:
        return self.pos


def load_simulation_panel_queries(
    benchmark: str,
    panel_id: str | None = None,
    board: str | None = None,
) -> list[dict[str, Any]]:
    """Load frozen observation panel grid specifications (B0/B1) from data/benchmarks/."""
    design = json.loads(resolve_benchmark_data("observation_panel_design.json").read_text(encoding="utf-8"))
    latin_doc = json.loads(resolve_benchmark_data("frozen_latin_permutations.json").read_text(encoding="utf-8"))
    perms_by_seed = latin_doc["permutations_by_seed"]
    proto = design["panel_protocol"]

    bench_specs = design["benchmarks"]
    if benchmark not in bench_specs:
        raise ValueError(f"Unsupported simulation benchmark: {benchmark!r}.")
    spec = bench_specs[benchmark]

    targets: list[tuple[str | None, dict[str, Any]]] = []
    if benchmark == "robocoliseum":
        boards_dict = spec["boards"]
        if board is not None:
            if board not in boards_dict:
                raise ValueError(f"Unsupported RoboColiseum board: {board!r}.")
            targets.append((board, boards_dict[board]))
        else:
            for b_name, b_spec in boards_dict.items():
                targets.append((b_name, b_spec))
    else:
        targets.append((None, spec))

    out: list[dict[str, Any]] = []
    for board_name, target_spec in targets:
        latin_seeds_by_panel: dict[str, list[int]] = target_spec["latin_seeds"]
        scored_ch = target_spec.get("scored_channels", target_spec.get("scored_action_channels"))
        for pid, seeds in latin_seeds_by_panel.items():
            if panel_id is not None and pid != panel_id:
                continue
            for grid_idx, seed in enumerate(seeds):
                perm = perms_by_seed[str(seed)]
                out.append(
                    {
                        "benchmark": benchmark,
                        "board": board_name,
                        "panel_id": pid,
                        "grid_index": grid_idx,
                        "latin_seed": int(seed),
                        "observations_per_grid": int(proto["observations_per_grid"]),
                        "noise_draws_per_grid": int(proto["noise_draws_per_grid"]),
                        "queries_per_grid": int(proto["queries_per_grid"]),
                        "embodiment": spec["embodiment"],
                        "camera_views": list(spec["camera_views"]),
                        "scored_channels": int(scored_ch),
                        "pi_O": list(perm["pi_O"]),
                        "pi_Q": list(perm["pi_Q"]),
                    }
                )
    return out


def stream_hdf5_observation_frames(
    hdf5_path: Path,
    frame_index: int,
    camera_keys: tuple[str, ...],
    state_key: str = "observations/qpos",
    device: torch.device | str = "cuda",
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Read only the selected observation frame images & proprioceptive state from a local HDF5 episode."""
    import h5py

    images: dict[str, torch.Tensor] = {}
    with h5py.File(hdf5_path, "r") as handle:
        for cam in camera_keys:
            if cam in handle:
                raw = handle[cam][frame_index]
                images[cam] = torch.as_tensor(raw, device=device)
        state_raw = handle[state_key][frame_index] if state_key in handle else [0.0] * 14
        state = torch.as_tensor(state_raw, device=device, dtype=torch.float32)
    return images, state


def ensure_cache_dir(subdir: str) -> Path:
    """Create and return a data-disk cache subdirectory for streamed selected inputs."""
    path = CACHE_ROOT / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path

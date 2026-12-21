"""Interface contract registry for the 31 simulation VLA models (69 configs)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from paths import resolve_config
from historical_settings import RELATIVE_CALL_POSITIONS


@dataclass(frozen=True)
class ModelConfigContract:
    """Frozen native readout contract for one (model_id, benchmark, board) configuration."""

    model_id: int
    name: str
    family: str
    adapter_module: str
    benchmark: str
    board: str | None
    repo_id: str
    revision: str
    noise_horizon: int
    noise_channels: int
    scored_channels: int
    effective_channels: tuple[int, ...]
    action_q_time_indices: tuple[int, ...]
    hidden_width: int
    nfe: int
    readout_module: str
    prediction_type: str
    host_env: str
    overlay: str | None
    readout_position: str = "input"

    def relative_call_indices(self) -> dict[float, int]:
        """Map relative call positions (0%, 25%, 50%, 75%, 100%) to 1-indexed native calls."""
        total = self.nfe
        return {r: 1 + int(r * (total - 1) + 0.5) for r in RELATIVE_CALL_POSITIONS}


class ModelRegistry:
    """Loads and validates configs/model_registry.json for simulation models."""

    def __init__(self, config_path: str = "model_registry.json") -> None:
        raw = json.loads(resolve_config(config_path).read_text(encoding="utf-8"))
        self.models: dict[int, dict[str, Any]] = {int(m["model_id"]): m for m in raw["models"]}
        self.archived_depth_models: dict[int, dict[str, Any]] = {
            int(m["model_id"]): m for m in raw.get("archived_depth_only_models", [])
        }
        self._contracts: dict[tuple[int, str, str | None], ModelConfigContract] = {}
        for mid, entry in self.models.items():
            for cfg in entry["benchmarks"]:
                bench = str(cfg["benchmark"])
                board = cfg.get("board")
                horizon, channels = int(cfg["noise_shape"][0]), int(cfg["noise_shape"][1])
                scored = int(cfg["scored_channels"])
                eff = tuple(cfg["effective_channels"])
                if len(set(eff)) != scored or len(eff) != scored or not all(0 <= c < channels for c in eff):
                    raise ValueError(f"Invalid native channel map for {mid}/{bench}/{board}")
                times = tuple(cfg.get("action_q_time_indices") or [0, 1, 2, 3])
                contract = ModelConfigContract(
                    model_id=mid,
                    name=str(entry["name"]),
                    family=str(entry["family"]),
                    adapter_module=str(entry["adapter_module"]),
                    benchmark=bench,
                    board=board,
                    repo_id=str(cfg.get("repo_id", entry["repo_id"])),
                    revision=str(cfg.get("revision", entry["revision"])),
                    noise_horizon=horizon,
                    noise_channels=channels,
                    scored_channels=scored,
                    effective_channels=eff,
                    action_q_time_indices=times,
                    hidden_width=int(cfg["hidden_width"]),
                    nfe=int(cfg["nfe"]),
                    readout_module=str(cfg["readout_module"]),
                    prediction_type=str(cfg.get("prediction_type", entry["prediction_type"])),
                    host_env=str(entry["host_env"]),
                    overlay=entry.get("overlay"),
                    readout_position=cfg["readout_position"],
                )
                self._contracts[(mid, bench, board)] = contract

    def get(self, model_id: int, benchmark: str, board: str | None = None) -> ModelConfigContract:
        key = (int(model_id), benchmark, board)
        if key not in self._contracts:
            raise KeyError(f"Unregistered simulation model config: model_id={model_id}, bench={benchmark}, board={board}")
        return self._contracts[key]

    def list_configs(self, benchmark: str | None = None, board: str | None = None) -> list[ModelConfigContract]:
        out = []
        for contract in self._contracts.values():
            if benchmark is not None and contract.benchmark != benchmark:
                continue
            if board is not None and contract.board != board:
                continue
            out.append(contract)
        return sorted(out, key=lambda c: (c.benchmark, str(c.board or ""), c.model_id))

"""Portable PyTorch checkpoint save/load helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from simba_core.model import ModelConfig, SIMBATransformer


def save_checkpoint(
    path: str | Path,
    model: SIMBATransformer,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    epoch: int = 0,
    step: int = 0,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "simba-transformer-checkpoint",
        "version": 1,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "epoch": epoch,
        "step": step,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    torch.save(payload, destination)


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[SIMBATransformer, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "simba-transformer-checkpoint":
        raise ValueError("not a supported SIMBA Transformer checkpoint")
    if payload.get("version") != 1:
        raise ValueError("unsupported SIMBA checkpoint version")
    config_data = payload.get("model_config")
    state = payload.get("model_state")
    if not isinstance(config_data, dict) or not isinstance(state, dict):
        raise TypeError("checkpoint model configuration and weights must be objects")
    model = SIMBATransformer(ModelConfig.from_dict(config_data))
    model.load_state_dict(state, strict=True)
    model.to(map_location)
    return model, payload

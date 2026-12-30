"""Atomic, versioned PyTorch checkpoint save/load helpers."""

from __future__ import annotations

import json
import os
import random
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
    data_fingerprint: str | None = None,
    scaler: Any | None = None,
) -> None:
    """Atomically persist model/training state and reproducibility metadata."""
    if epoch < 0 or step < 0:
        raise ValueError("epoch and step must be non-negative")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "simba-transformer-checkpoint",
        "version": 1,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "epoch": epoch,
        "step": step,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state_json": json.dumps(random.getstate()),
    }
    if data_fingerprint is not None:
        payload["data_fingerprint"] = data_fingerprint
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def restore_rng_state(payload: dict[str, Any]) -> None:
    """Restore RNG state when present; legacy v1 checkpoints remain compatible."""
    torch_state = payload.get("torch_rng_state")
    if isinstance(torch_state, torch.Tensor):
        torch.set_rng_state(torch_state.cpu())
    state_json = payload.get("python_rng_state_json")
    if isinstance(state_json, str):
        values = json.loads(state_json)

        def as_tuple(value: Any) -> Any:
            return tuple(as_tuple(item) for item in value) if isinstance(value, list) else value

        random.setstate(as_tuple(values))


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[SIMBATransformer, dict[str, Any]]:
    """Load a validated SIMBA checkpoint without changing global RNG state."""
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

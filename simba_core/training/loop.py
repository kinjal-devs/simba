"""Minimal CPU/GPU training and evaluation loop."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from simba_core.model import SIMBATransformer
from simba_core.training.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from simba_core.training.optimization import EarlyStopping, seed_everything, train_accumulated_epoch


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    gradient_clip: float = 1.0
    min_learning_rate_ratio: float = 0.1
    seed: int = 42
    device: str = "cpu"
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0

    def __post_init__(self) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (self.epochs, self.batch_size, self.seed)):
            raise TypeError("epochs, batch_size, and seed must be integers")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if isinstance(self.gradient_accumulation_steps, bool) or not isinstance(self.gradient_accumulation_steps, int) or self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        if self.early_stopping_patience is not None and (isinstance(self.early_stopping_patience, bool) or not isinstance(self.early_stopping_patience, int) or self.early_stopping_patience < 1):
            raise ValueError("early_stopping_patience must be a positive integer or None")
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be finite and non-negative")
        numeric = (self.learning_rate, self.weight_decay, self.gradient_clip, self.min_learning_rate_ratio)
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("training numeric settings must be finite")
        if self.learning_rate <= 0 or self.gradient_clip <= 0:
            raise ValueError("learning_rate and gradient_clip must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be in the range [0, 1]")


def _perplexity(loss: float | None) -> float | None:
    if loss is None:
        return None
    if loss >= math.log(sys.float_info.max):
        return math.inf
    return math.exp(loss)


def train_one_step(
    model: SIMBATransformer,
    batch: tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    gradient_clip: float = 1.0,
) -> float:
    model.train()
    device = next(model.parameters()).device
    inputs, targets = (item.to(device) for item in batch)
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(inputs, targets)
    if loss is None:
        raise RuntimeError("model did not return a training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    optimizer.step()
    return float(loss.detach().cpu())


@torch.no_grad()
def evaluate_loss(model: SIMBATransformer, loader: DataLoader) -> float | None:
    """Return token-weighted mean loss without changing the model's mode."""
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    device = next(model.parameters()).device
    try:
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            count = int((targets != -100).sum().item())
            if not count:
                continue
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("evaluation produced a non-finite loss")
            weighted_loss += float(loss.cpu()) * count
            token_count += count
    finally:
        model.train(was_training)
    return weighted_loss / token_count if token_count else None

def train_model(
    model: SIMBATransformer,
    train_dataset: torch.utils.data.Dataset,
    validation_dataset: torch.utils.data.Dataset | None = None,
    *,
    config: TrainingConfig | None = None,
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    data_fingerprint: str | None = None,
    best_checkpoint_path: str | Path | None = None,
) -> list[dict[str, float | int | None]]:
    settings = config or TrainingConfig()
    if best_checkpoint_path is not None and validation_dataset is None:
        raise ValueError("best_checkpoint_path requires a validation dataset")
    if settings.early_stopping_patience is not None and validation_dataset is None:
        raise ValueError("early stopping requires a validation dataset")
    seed_everything(settings.seed)
    device = torch.device(settings.device)
    model.to(device)
    train_loader = DataLoader(train_dataset, batch_size=settings.batch_size, shuffle=True)
    validation_loader = (
        DataLoader(validation_dataset, batch_size=settings.batch_size)
        if validation_dataset is not None
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / settings.gradient_accumulation_steps)
    total_steps = max(1, settings.epochs * steps_per_epoch)
    minimum_ratio = settings.min_learning_rate_ratio

    def cosine_multiplier(current_step: int) -> float:
        progress = min(current_step, total_steps) / total_steps
        return minimum_ratio + (1.0 - minimum_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_multiplier)
    start_epoch = 0
    step = 0
    if resume_from is not None:
        restored, payload = load_checkpoint(resume_from, map_location=device)
        if restored.config != model.config:
            raise ValueError("resume checkpoint model configuration does not match")
        saved_fingerprint = payload.get("data_fingerprint")
        if data_fingerprint is not None and saved_fingerprint not in (None, data_fingerprint):
            raise ValueError("resume checkpoint dataset fingerprint does not match")
        model.load_state_dict(restored.state_dict(), strict=True)
        optimizer_state = payload.get("optimizer_state")
        if not isinstance(optimizer_state, dict):
            raise ValueError("resume checkpoint does not contain optimizer state")
        optimizer.load_state_dict(optimizer_state)
        scheduler_state = payload.get("scheduler_state")
        if isinstance(scheduler_state, dict):
            scheduler.load_state_dict(scheduler_state)
        start_epoch = int(payload.get("epoch", 0))
        step = int(payload.get("step", 0))
        restore_rng_state(payload)

    history: list[dict[str, float | int | None]] = []
    best_validation_loss = math.inf
    stopper = (
        EarlyStopping(patience=settings.early_stopping_patience, min_delta=settings.early_stopping_min_delta)
        if settings.early_stopping_patience is not None else None
    )
    for epoch in range(start_epoch + 1, settings.epochs + 1):
        train_report = train_accumulated_epoch(
            model, train_loader, optimizer,
            accumulation_steps=settings.gradient_accumulation_steps,
            gradient_clip=settings.gradient_clip,
        )
        optimizer_steps = int(train_report["optimizer_steps"])
        for _ in range(optimizer_steps):
            scheduler.step()
        step += optimizer_steps
        validation_loss = (
            evaluate_loss(model, validation_loader) if validation_loader is not None else None
        )
        train_loss = float(train_report["loss"])
        history.append(
            {
                "epoch": epoch,
                "step": step,
                "train_loss": train_loss,
                "train_perplexity": _perplexity(train_loss),
                "validation_loss": validation_loss,
                "validation_perplexity": _perplexity(validation_loss),
                "learning_rate": scheduler.get_last_lr()[0],
            }
        )
        if best_checkpoint_path is not None and validation_loss is not None and validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                step=step,
                data_fingerprint=data_fingerprint,
            )
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                step=step,
                data_fingerprint=data_fingerprint,
            )
        if stopper is not None and validation_loss is not None and stopper.update(validation_loss):
            break
    return history

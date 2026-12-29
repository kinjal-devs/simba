"""Minimal CPU/GPU training and evaluation loop."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from simba_core.model import SIMBATransformer
from simba_core.training.checkpoint import load_checkpoint, save_checkpoint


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

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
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
    model.eval()
    losses: list[float] = []
    device = next(model.parameters()).device
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        _, loss = model(inputs, targets)
        if loss is not None:
            losses.append(float(loss.cpu()))
    return sum(losses) / len(losses) if losses else None


def train_model(
    model: SIMBATransformer,
    train_dataset: torch.utils.data.Dataset,
    validation_dataset: torch.utils.data.Dataset | None = None,
    *,
    config: TrainingConfig | None = None,
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> list[dict[str, float | int | None]]:
    settings = config or TrainingConfig()
    torch.manual_seed(settings.seed)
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
    total_steps = max(1, settings.epochs * len(train_loader))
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

    history: list[dict[str, float | int | None]] = []
    for epoch in range(start_epoch + 1, settings.epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for batch in train_loader:
            batch_losses.append(
                train_one_step(model, batch, optimizer, gradient_clip=settings.gradient_clip)
            )
            scheduler.step()
            step += 1
        if not batch_losses:
            raise ValueError("training dataset produced no batches")
        validation_loss = (
            evaluate_loss(model, validation_loader) if validation_loader is not None else None
        )
        train_loss = sum(batch_losses) / len(batch_losses)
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
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                step=step,
            )
    return history

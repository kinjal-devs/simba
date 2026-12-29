"""Reproducibility, token-weighted gradient accumulation and early stopping."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from simba_core.model import SIMBATransformer


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch RNGs for repeatable local experiments."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class EarlyStopping:
    """Stop after a configured number of validation epochs without improvement."""

    patience: int = 3
    min_delta: float = 0.0
    best_loss: float = math.inf
    bad_epochs: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.patience, bool) or not isinstance(self.patience, int) or self.patience < 1:
            raise ValueError("patience must be a positive integer")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and non-negative")

    def update(self, validation_loss: float) -> bool:
        """Record one validation loss and return whether training should stop."""
        if isinstance(validation_loss, bool) or not isinstance(validation_loss, (int, float)):
            raise TypeError("validation_loss must be numeric")
        if not math.isfinite(validation_loss) or validation_loss < 0:
            raise ValueError("validation_loss must be finite and non-negative")
        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = float(validation_loss)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, int | float]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "bad_epochs": self.bad_epochs,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state.get("patience") != self.patience or state.get("min_delta") != self.min_delta:
            raise ValueError("early-stopping configuration does not match saved state")
        best = state.get("best_loss")
        bad = state.get("bad_epochs")
        if isinstance(best, bool) or not isinstance(best, (int, float)) or math.isnan(best):
            raise ValueError("invalid saved best_loss")
        if isinstance(bad, bool) or not isinstance(bad, int) or bad < 0:
            raise ValueError("invalid saved bad_epochs")
        self.best_loss = float(best)
        self.bad_epochs = bad


def train_accumulated_epoch(
    model: SIMBATransformer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    accumulation_steps: int = 1,
    gradient_clip: float = 1.0,
) -> dict[str, float | int]:
    """Train one epoch using token-weighted micro-batch gradient accumulation."""
    if isinstance(accumulation_steps, bool) or not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    if not math.isfinite(gradient_clip) or gradient_clip <= 0:
        raise ValueError("gradient_clip must be finite and positive")
    try:
        total_batches = len(loader)
    except TypeError as exc:
        raise ValueError("loader must have a known finite length") from exc
    if total_batches == 0:
        raise ValueError("training loader is empty")

    model.train()
    device = next(model.parameters()).device
    weighted_loss = 0.0
    token_count = 0
    optimizer_steps = 0
    iterator = iter(loader)
    consumed = 0
    while consumed < total_batches:
        group_size = min(accumulation_steps, total_batches - consumed)
        group = [next(iterator) for _ in range(group_size)]
        counts = [int((targets != -100).sum().item()) for _, targets in group]
        group_tokens = sum(counts)
        if group_tokens == 0:
            consumed += group_size
            continue
        optimizer.zero_grad(set_to_none=True)
        for (inputs, targets), count in zip(group, counts, strict=True):
            if count == 0:
                continue
            _, loss = model(inputs.to(device), targets.to(device))
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("training produced a non-finite loss")
            (loss * (count / group_tokens)).backward()
            weighted_loss += float(loss.detach().cpu()) * count
            token_count += count
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        optimizer_steps += 1
        consumed += group_size

    if token_count == 0:
        raise ValueError("training loader contains no supervised target tokens")
    return {
        "loss": weighted_loss / token_count,
        "token_count": token_count,
        "batches": total_batches,
        "optimizer_steps": optimizer_steps,
    }

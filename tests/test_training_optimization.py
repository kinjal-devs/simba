import random

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.training.loop import TrainingConfig, train_model
from simba_core.training.optimization import EarlyStopping, seed_everything, train_accumulated_epoch


class TinyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs, targets):
        return None, ((self.weight * inputs - targets) ** 2).mean()


def test_early_stopping_tracks_patience_and_state():
    stopper = EarlyStopping(patience=2, min_delta=0.01)
    assert stopper.update(1.0) is False
    assert stopper.update(0.995) is False
    assert stopper.update(0.99) is True
    restored = EarlyStopping(patience=2, min_delta=0.01)
    restored.load_state_dict(stopper.state_dict())
    assert restored.best_loss == pytest.approx(1.0)
    assert restored.bad_epochs == 2


def test_early_stopping_rejects_invalid_values():
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)
    with pytest.raises(ValueError):
        EarlyStopping().update(float("nan"))


def test_seed_everything_repeats_python_and_torch_rngs():
    seed_everything(123)
    first = (random.random(), torch.rand(1).item())
    seed_everything(123)
    second = (random.random(), torch.rand(1).item())
    assert first == second


def test_gradient_accumulation_handles_partial_final_group():
    model = TinyRegressor()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    dataset = TensorDataset(torch.ones(5, 1), torch.ones(5, 1))
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    report = train_accumulated_epoch(model, loader, optimizer, accumulation_steps=2)
    assert report["batches"] == 5
    assert report["optimizer_steps"] == 3
    assert report["token_count"] == 5
    assert report["loss"] >= 0


def test_gradient_accumulation_validates_settings():
    model = TinyRegressor()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.ones(1, 1)))
    with pytest.raises(ValueError):
        train_accumulated_epoch(model, loader, optimizer, accumulation_steps=0)



def test_training_config_exposes_integrated_accumulation_and_early_stopping():
    config = TrainingConfig(
        gradient_accumulation_steps=4,
        early_stopping_patience=3,
        early_stopping_min_delta=0.001,
    )
    assert config.gradient_accumulation_steps == 4
    assert config.early_stopping_patience == 3


def test_training_config_rejects_invalid_accumulation_and_stopping():
    with pytest.raises(ValueError):
        TrainingConfig(gradient_accumulation_steps=0)
    with pytest.raises(ValueError):
        TrainingConfig(early_stopping_patience=0)



def test_train_model_uses_integrated_gradient_accumulation():
    model = SIMBATransformer(
        ModelConfig(
            vocab_size=16,
            context_length=4,
            d_model=16,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
        )
    )
    inputs = torch.randint(0, 16, (5, 4))
    targets = torch.randint(0, 16, (5, 4))
    dataset = TensorDataset(inputs, targets)
    history = train_model(
        model,
        dataset,
        config=TrainingConfig(
            epochs=1,
            batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
        ),
    )
    assert len(history) == 1
    assert history[0]["step"] == 3

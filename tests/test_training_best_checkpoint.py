import pytest

torch = pytest.importorskip("torch")

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.training import TokenBlockDataset, TrainingConfig, train_model
from simba_core.training.checkpoint import load_checkpoint


def _model():
    return SIMBATransformer(ModelConfig(vocab_size=32, context_length=4, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2))


def test_training_saves_best_validation_checkpoint(tmp_path):
    train = TokenBlockDataset(list(range(1, 25)), block_size=4)
    validation = TokenBlockDataset(list(range(2, 26)), block_size=4)
    best_path = tmp_path / "best.pt"
    history = train_model(
        _model(), train, validation,
        config=TrainingConfig(epochs=2, batch_size=2, seed=21),
        best_checkpoint_path=best_path,
    )
    assert len(history) == 2
    restored, payload = load_checkpoint(best_path)
    assert payload["epoch"] in (1, 2)
    assert restored.config.context_length == 4


def test_best_checkpoint_requires_validation_data(tmp_path):
    train = TokenBlockDataset(list(range(1, 17)), block_size=4)
    with pytest.raises(ValueError, match="validation dataset"):
        train_model(
            _model(), train,
            config=TrainingConfig(epochs=1, batch_size=2),
            best_checkpoint_path=tmp_path / "best.pt",
        )

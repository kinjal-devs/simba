import pytest

torch = pytest.importorskip("torch")

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.training import (
    TokenBlockDataset,
    TrainingConfig,
    train_model,
    train_one_step,
)
from simba_core.training.checkpoint import load_checkpoint


def tiny_model() -> SIMBATransformer:
    return SIMBATransformer(
        ModelConfig(
            vocab_size=32,
            context_length=4,
            d_model=8,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
        )
    )


def test_token_block_dataset_shifts_targets() -> None:
    dataset = TokenBlockDataset([1, 2, 3, 4, 5, 6], block_size=4)
    inputs, targets = dataset[0]
    assert inputs.tolist() == [1, 2, 3, 4]
    assert targets.tolist() == [2, 3, 4, 5]
    assert len(dataset) == 1


def test_train_one_step_updates_parameters() -> None:
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.output.weight.detach().clone()
    loss = train_one_step(
        model,
        (torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])),
        optimizer,
    )
    assert loss > 0
    assert not torch.equal(before, model.output.weight)


def test_training_and_checkpoint_round_trip(tmp_path) -> None:
    dataset = TokenBlockDataset(list(range(1, 17)), block_size=4)
    model = tiny_model()
    path = tmp_path / "checkpoints" / "tiny.pt"
    history = train_model(
        model,
        dataset,
        config=TrainingConfig(epochs=1, batch_size=2, seed=7),
        checkpoint_path=path,
    )
    assert len(history) == 1
    assert history[0]["train_loss"] is not None
    restored, payload = load_checkpoint(path)
    assert payload["epoch"] == 1
    assert payload["step"] == (len(dataset) + 1) // 2
    model.eval()
    restored.eval()
    sample = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        expected, _ = model(sample)
        actual, _ = restored(sample)
    torch.testing.assert_close(expected, actual)


def test_training_can_resume_from_checkpoint(tmp_path) -> None:
    dataset = TokenBlockDataset(list(range(1, 17)), block_size=4)
    path = tmp_path / "resume.pt"
    train_model(
        tiny_model(),
        dataset,
        config=TrainingConfig(epochs=1, batch_size=2, seed=9),
        checkpoint_path=path,
    )
    history = train_model(
        tiny_model(),
        dataset,
        config=TrainingConfig(epochs=2, batch_size=2, seed=9),
        checkpoint_path=path,
        resume_from=path,
    )
    assert len(history) == 1
    assert history[0]["epoch"] == 2
    assert history[0]["step"] == 2 * ((len(dataset) + 1) // 2)


def test_training_config_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        TrainingConfig(epochs=0)

from __future__ import annotations

import json
import random

import pytest

torch = pytest.importorskip("torch")

from simba_core.export.binary import MAGIC, export_checkpoint
from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import Tokenizer
from simba_core.training.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from simba_core.training.data import TokenBlockDataset
from simba_core.training.loop import TrainingConfig, train_model
from simba_core.training.m6 import InstructionDataset, evaluate_model, write_evaluation_report


def tiny_model():
    return SIMBATransformer(ModelConfig(vocab_size=260, context_length=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1))


def test_evaluation_reports_metrics_and_preserves_training_mode():
    model = tiny_model().train()
    dataset = TokenBlockDataset(list(range(4, 28)), block_size=4)
    report = evaluate_model(model, dataset, batch_size=2)
    assert report["token_count"] == len(dataset) * 4
    assert report["batch_count"] > 0
    assert report["loss"] > 0
    assert report["perplexity"] > 1
    assert model.training


def test_empty_evaluation_returns_null_metrics():
    class EmptyDataset(torch.utils.data.Dataset):
        def __len__(self): return 0
        def __getitem__(self, index): raise IndexError(index)
    report = evaluate_model(tiny_model(), EmptyDataset())
    assert report == {"loss": None, "perplexity": None, "token_count": 0, "batch_count": 0}


def test_report_is_valid_json_and_rejects_nan(tmp_path):
    path = write_evaluation_report({"loss": 1.2, "token_count": 5}, tmp_path / "nested" / "report.json")
    assert json.loads(path.read_text())["token_count"] == 5
    with pytest.raises(ValueError):
        write_evaluation_report({"loss": float("nan")}, path)


def test_instruction_dataset_masks_prompt_and_supervises_response():
    tokenizer = Tokenizer()
    dataset = InstructionDataset([{"instruction": "say hello", "response": "hello"}], tokenizer, 64)
    inputs, labels = dataset[0]
    assert inputs.dtype == torch.long and labels.dtype == torch.long
    assert (labels == -100).any()
    assert (labels != -100).any()
    assert labels[-1].item() == -100


def test_instruction_dataset_rejects_empty_and_oversized_response():
    tokenizer = Tokenizer()
    with pytest.raises(ValueError, match="non-empty"):
        InstructionDataset([{"instruction": "", "response": "x"}], tokenizer, 8)
    with pytest.raises(ValueError, match="exceeds block_size"):
        InstructionDataset([{"prompt": "x", "response": "long response"}], tokenizer, 4)


def test_checkpoint_restores_python_and_torch_rng(tmp_path):
    model = tiny_model()
    torch.manual_seed(17)
    random.seed(17)
    path = tmp_path / "rng.pt"
    save_checkpoint(path, model)
    expected_torch = torch.rand(3)
    expected_python = random.random()
    _, payload = load_checkpoint(path)
    torch.manual_seed(99)
    random.seed(99)
    restore_rng_state(payload)
    torch.testing.assert_close(torch.rand(3), expected_torch)
    assert random.random() == expected_python


def test_checkpoint_write_failure_preserves_previous_file(tmp_path, monkeypatch):
    model = tiny_model()
    path = tmp_path / "stable.pt"
    path.write_bytes(b"previous checkpoint")

    def fail_save(*args, **kwargs):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(path, model)
    assert path.read_bytes() == b"previous checkpoint"
    assert not path.with_name(path.name + ".tmp").exists()


def test_trained_checkpoint_exports_to_native_simba_format(tmp_path):
    model = tiny_model()
    dataset = TokenBlockDataset(list(range(4, 36)), block_size=8)
    checkpoint = tmp_path / "trained.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    artifact = tmp_path / "trained.simba"
    train_model(
        model,
        dataset,
        config=TrainingConfig(epochs=1, batch_size=2, seed=3),
        checkpoint_path=checkpoint,
    )
    Tokenizer().save(tokenizer_path)
    export_checkpoint(checkpoint, tokenizer_path, artifact)
    assert artifact.read_bytes().startswith(MAGIC)

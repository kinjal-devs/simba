from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import Tokenizer
from simba_core.training.data import TokenBlockDataset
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
from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from simba_core.export.binary import MAGIC
from simba_core.training.bootstrap import bootstrap_model
from simba_core.training.checkpoint import load_checkpoint
from simba_core.tokenizer import Tokenizer


def test_bootstrap_creates_a_trained_loadable_model(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "seed.txt").write_text(
        ("SIMBA learns language from token sequences. " * 20)
        + ("A language model predicts the next token. " * 20),
        encoding="utf-8",
    )
    output = tmp_path / "artifacts"

    result = bootstrap_model(
        corpus,
        output,
        vocab_size=280,
        block_size=8,
        batch_size=2,
        d_model=16,
        layers=1,
        heads=2,
        epochs=2,
        validation_fraction=0,
        test_fraction=0,
    )

    assert result["training_documents"] == 1
    assert result["history"]
    assert result["history"][-1]["train_loss"] is not None
    assert (output / "tokenizer.json").is_file()
    assert (output / "model.pt").is_file()
    assert (output / "model.simba").is_file()
    assert (output / "dataset-manifest.json").is_file()
    assert (output / "model.simba").read_bytes().startswith(MAGIC)

    tokenizer = Tokenizer.load(output / "tokenizer.json")
    model, checkpoint = load_checkpoint(output / "model.pt")
    assert tokenizer.vocab_size == model.config.vocab_size
    assert checkpoint["epoch"] == 2
    assert json.loads((output / "dataset-manifest.json").read_text())["format"] == "simba-dataset-manifest"

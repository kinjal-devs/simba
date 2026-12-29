import json
import sys

import pytest

torch = pytest.importorskip("torch")

from simba_core.tokenizer import Tokenizer
from simba_core.training.cli import main
from simba_core.training.checkpoint import load_checkpoint


def test_training_cli_uses_deterministic_three_way_pipeline(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "docs.jsonl"
    source.write_text(
        "".join(
            json.dumps({
                "text": (
                    f"SIMBA document {index} contains a tokenizer training sequence "
                    "and enough words for language model testing. "
                ) * 3
            }) + "\n"
            for index in range(40)
        ),
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    Tokenizer().save(tokenizer_path)
    manifest_path = tmp_path / "dataset-manifest.json"
    checkpoint_path = tmp_path / "checkpoint.pt"

    monkeypatch.setattr(sys, "argv", [
        "simba-train",
        str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--dataset-manifest", str(manifest_path),
        "--output", str(checkpoint_path),
        "--epochs", "1",
        "--block-size", "8",
        "--batch-size", "4",
        "--d-model", "8",
        "--layers", "1",
        "--heads", "2",
        "--validation-fraction", "0.1",
        "--test-fraction", "0.1",
    ])
    main()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["counts"]["train"] > 0
    assert manifest["counts"]["validation"] > 0
    assert manifest["counts"]["test"] > 0
    _, payload = load_checkpoint(checkpoint_path)
    assert payload["data_fingerprint"] == manifest["dataset_sha256"]

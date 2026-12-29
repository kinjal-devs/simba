from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from simba_core.export.binary import MAGIC, export_checkpoint
from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import Tokenizer
from simba_core.training.checkpoint import save_checkpoint


def test_export_writes_self_contained_fp32_model(tmp_path) -> None:
    model = SIMBATransformer(ModelConfig(vocab_size=260, context_length=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1))
    checkpoint = tmp_path / "model.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    output = tmp_path / "model.simba"
    save_checkpoint(checkpoint, model)
    Tokenizer().save(tokenizer_path)
    result = export_checkpoint(checkpoint, tokenizer_path, output)
    data = result.read_bytes()
    assert result == output
    assert data.startswith(MAGIC)
    assert len(data) > 100


def test_export_rejects_mismatched_tokenizer(tmp_path) -> None:
    model = SIMBATransformer(ModelConfig(vocab_size=260, context_length=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1))
    checkpoint = tmp_path / "model.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    save_checkpoint(checkpoint, model)
    Tokenizer().save(tokenizer_path)
    Tokenizer().save(tmp_path / "other.json")
    # A deliberately incompatible model vocabulary must fail before writing an artifact.
    larger = SIMBATransformer(ModelConfig(vocab_size=261, context_length=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1))
    save_checkpoint(checkpoint, larger)
    with pytest.raises(ValueError, match="does not match"):
        export_checkpoint(checkpoint, tokenizer_path, tmp_path / "bad.simba")

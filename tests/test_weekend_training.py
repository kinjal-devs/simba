"""Tests for the native weekend runner's data boundary and checkpoint support."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest


def test_token_blocks_use_bounded_existing_tokenizer(monkeypatch):
    torch = pytest.importorskip("torch")
    from simba_core.tokenizer import BPETrainer
    from simba_core.training.weekend import token_blocks

    rows = [
        {"text": "first story has enough text"},
        {"text": "second story also has enough text"},
        {"text": "this third story must not be consumed"},
    ]
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *args, **kwargs: iter(rows)),
    )
    tokenizer = BPETrainer(vocab_size=260, min_frequency=1).train(
        ["first story has enough text", "second story also has enough text"]
    )
    blocks = token_blocks(tokenizer, "train", stories=2, block_size=4)
    assert blocks.dtype == torch.long
    assert blocks.ndim == 2
    assert blocks.shape[1] == 5
    # The third row is outside the requested bounded slice.
    expected_tokens = tokenizer.encode(rows[0]["text"]) + [2] + tokenizer.encode(rows[1]["text"]) + [2]
    assert blocks.numel() <= len(expected_tokens)


def test_checkpoint_persists_optional_scaler_state(tmp_path):
    torch = pytest.importorskip("torch")
    from simba_core.model import ModelConfig, SIMBATransformer
    from simba_core.training.checkpoint import load_checkpoint, save_checkpoint

    model = SIMBATransformer(
        ModelConfig(vocab_size=260, context_length=8, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2)
    )
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    path = tmp_path / "latest.pt"
    save_checkpoint(path, model, optimizer=optimizer, scaler=scaler, step=7)
    restored, payload = load_checkpoint(path)
    assert restored.config == model.config
    assert payload["step"] == 7
    assert payload["scaler_state"] == scaler.state_dict()

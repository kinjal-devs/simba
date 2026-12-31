from __future__ import annotations

import torch

from simba_core.tokenizer import Tokenizer
from simba_core.training.streaming import (
    StreamingTokenBlocks,
    iter_text_records,
    sample_stream_for_tokenizer,
)


def test_iter_text_records_enforces_document_and_character_limits() -> None:
    rows = [
        {"text": " first document "},
        {"text": ""},
        {"text": "second document"},
        {"other": "ignored"},
        {"text": "third document"},
    ]
    result = list(
        iter_text_records(
            rows,
            max_documents=2,
            max_chars_per_document=20,
            max_total_chars=22,
        )
    )
    assert result == ["first document", "second d"]
    assert sum(map(len, result)) <= 22


def test_tokenizer_sample_is_bounded_and_skips_invalid_rows() -> None:
    rows = [{"text": "a" * 20}, {"text": None}, {"text": "b" * 20}]
    result = sample_stream_for_tokenizer(
        rows,
        max_documents=10,
        max_chars_per_document=12,
        max_total_chars=18,
    )
    assert result == ["a" * 12, "b" * 6]


def test_streaming_token_blocks_yield_bounded_fixed_windows() -> None:
    records = [{"text": "A short sentence. " * 30}]
    dataset = StreamingTokenBlocks(
        records,
        Tokenizer(),
        block_size=8,
        chunk_chars=64,
        max_documents=1,
        max_chars_per_document=1_000,
        max_total_chars=1_000,
        max_examples=3,
        shuffle_buffer=2,
    )
    windows = list(dataset)
    assert len(windows) == 3
    for inputs, targets in windows:
        assert inputs.shape == (8,)
        assert targets.shape == (8,)
        assert inputs.dtype == torch.long
        assert targets.dtype == torch.long

def test_open_huggingface_stream_selects_only_text_column(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    from simba_core.training.streaming import open_huggingface_stream

    class FakeStream:
        def shuffle(self, *, seed, buffer_size):
            assert seed == 7
            assert buffer_size == 5
            return self

    calls = {}
    def fake_load_dataset(dataset_id, **kwargs):
        calls["dataset_id"] = dataset_id
        calls.update(kwargs)
        return FakeStream()

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    stream = open_huggingface_stream(shuffle_buffer=5, seed=7)

    assert isinstance(stream, FakeStream)
    assert calls == {
        "dataset_id": "PleIAs/English-PD",
        "split": "train",
        "streaming": True,
        "columns": ["text"],
    }


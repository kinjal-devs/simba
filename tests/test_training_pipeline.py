from __future__ import annotations

import hashlib

import pytest

torch = pytest.importorskip("torch")

from simba_core.tokenizer import Tokenizer
from simba_core.training.corpus import DatasetSplits, Document
from simba_core.training.pipeline import (
    build_data_loaders,
    build_tokenized_splits,
    save_tokenizer,
    train_tokenizer,
)


def make_document(text: str) -> Document:
    return Document("memory.txt", text, hashlib.sha256(text.encode("utf-8")).hexdigest())


def make_splits() -> DatasetSplits:
    return DatasetSplits(
        train=(make_document("train corpus alpha beta " * 8),),
        validation=(make_document("validation only words " * 8),),
        test=(make_document("heldout test phrase " * 8),),
        duplicates_removed=0,
        blank_records_removed=0,
    )


def test_tokenizer_is_trained_from_training_split_only() -> None:
    splits = make_splits()
    tokenizer = train_tokenizer(splits.train, vocab_size=270, min_frequency=2)
    learned_bytes = b"".join(merge.token_bytes for merge in tokenizer.merges)
    assert b"validation only words" not in learned_bytes
    assert b"heldout test phrase" not in learned_bytes
    assert tokenizer.decode(tokenizer.encode("SIMBA UTF-8 ☃")) == "SIMBA UTF-8 ☃"


def test_tokenized_splits_are_independent_and_add_document_markers() -> None:
    splits = make_splits()
    tokenizer = train_tokenizer(splits.train, vocab_size=260, min_frequency=2)
    result = build_tokenized_splits(splits, tokenizer, block_size=8)
    assert result.train_tokens[0] == 1
    assert result.train_tokens[-1] == 2
    assert result.validation_tokens[0] == 1
    assert result.validation_tokens[-1] == 2
    assert result.test_tokens[0] == 1
    assert result.test_tokens[-1] == 2
    assert len(result.train_dataset) > 0
    assert result.validation_dataset is not None
    assert result.test_dataset is not None


def test_short_validation_and_test_splits_do_not_break_training() -> None:
    splits = DatasetSplits(
        train=(make_document("enough training text " * 8),),
        validation=(make_document("x"),),
        test=(),
        duplicates_removed=0,
        blank_records_removed=0,
    )
    tokenizer = train_tokenizer(splits.train, vocab_size=260)
    result = build_tokenized_splits(splits, tokenizer, block_size=8)
    assert result.validation_dataset is None
    assert result.test_dataset is None


def test_short_training_split_fails_with_actionable_message() -> None:
    splits = DatasetSplits(
        train=(make_document("tiny"),),
        validation=(),
        test=(),
        duplicates_removed=0,
        blank_records_removed=0,
    )
    tokenizer = train_tokenizer(splits.train, vocab_size=260)
    with pytest.raises(ValueError, match="need at least"):
        build_tokenized_splits(splits, tokenizer, block_size=32)


def test_data_loaders_shuffle_only_training_and_are_seeded() -> None:
    splits = make_splits()
    tokenizer = train_tokenizer(splits.train, vocab_size=260)
    tokenized = build_tokenized_splits(splits, tokenizer, block_size=8, stride=1)
    first = build_data_loaders(tokenized, batch_size=2, seed=17)
    second = build_data_loaders(tokenized, batch_size=2, seed=17)
    for (first_inputs, first_targets), (second_inputs, second_targets) in zip(
        first.train, second.train, strict=True
    ):
        torch.testing.assert_close(first_inputs, second_inputs)
        torch.testing.assert_close(first_targets, second_targets)
    assert first.validation is not None
    assert first.test is not None
    assert first.validation.sampler.__class__.__name__ == "SequentialSampler"
    assert first.test.sampler.__class__.__name__ == "SequentialSampler"


def test_tokenizer_round_trip_and_invalid_loader_arguments(tmp_path) -> None:
    tokenizer = train_tokenizer(make_splits().train, vocab_size=260)
    path = save_tokenizer(tokenizer, tmp_path / "nested" / "tokenizer.json")
    restored = Tokenizer.load(path)
    assert restored.encode("reproducible") == tokenizer.encode("reproducible")
    tokenized = build_tokenized_splits(make_splits(), tokenizer, block_size=8)
    with pytest.raises(ValueError, match="batch_size"):
        build_data_loaders(tokenized, batch_size=0)
    with pytest.raises(TypeError, match="seed"):
        build_data_loaders(tokenized, batch_size=2, seed=True)
    with pytest.raises(ValueError, match="positive integer"):
        build_data_loaders(tokenized, batch_size=True)
    with pytest.raises(ValueError, match="stride"):
        build_tokenized_splits(make_splits(), tokenizer, block_size=8, stride=0)

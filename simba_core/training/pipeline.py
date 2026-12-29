"""Tokenizer and DataLoader integration for prepared SIMBA corpus splits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from simba_core.tokenizer import BOS_ID, EOS_ID, BPETrainer, Tokenizer
from simba_core.training.corpus import DatasetSplits, Document
from simba_core.training.data import TokenBlockDataset


@dataclass(frozen=True)
class TokenizedSplits:
    """Token IDs and next-token datasets kept strictly within their source split."""

    train_tokens: tuple[int, ...]
    validation_tokens: tuple[int, ...]
    test_tokens: tuple[int, ...]
    train_dataset: TokenBlockDataset
    validation_dataset: TokenBlockDataset | None
    test_dataset: TokenBlockDataset | None


@dataclass(frozen=True)
class TrainingDataLoaders:
    """Deterministically seeded training loader and ordered evaluation loaders."""

    train: DataLoader
    validation: DataLoader | None
    test: DataLoader | None


def train_tokenizer(
    training_documents: Sequence[Document],
    *,
    vocab_size: int = 512,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train BPE on training documents only; validation/test text is never inspected."""
    if not training_documents:
        raise ValueError("cannot train a tokenizer without training documents")
    return BPETrainer(vocab_size=vocab_size, min_frequency=min_frequency).train(
        document.text for document in training_documents
    )


def _encode_split(
    documents: Sequence[Document],
    tokenizer: Tokenizer,
    *,
    add_bos: bool,
    add_eos: bool,
) -> tuple[int, ...]:
    tokens: list[int] = []
    for document in documents:
        if add_bos:
            tokens.append(BOS_ID)
        tokens.extend(tokenizer.encode(document.text))
        if add_eos:
            tokens.append(EOS_ID)
    return tuple(tokens)


def build_tokenized_splits(
    splits: DatasetSplits,
    tokenizer: Tokenizer,
    *,
    block_size: int,
    stride: int | None = None,
    add_bos: bool = True,
    add_eos: bool = True,
) -> TokenizedSplits:
    """Encode each split independently and build fixed-size next-token datasets.

    Documents are separated with BOS/EOS markers. Windows never cross from one
    dataset split into another, preventing validation/test text leakage.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if stride is not None and (
        isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0
    ):
        raise ValueError("stride must be a positive integer")

    train_tokens = _encode_split(
        splits.train, tokenizer, add_bos=add_bos, add_eos=add_eos
    )
    validation_tokens = _encode_split(
        splits.validation, tokenizer, add_bos=add_bos, add_eos=add_eos
    )
    test_tokens = _encode_split(splits.test, tokenizer, add_bos=add_bos, add_eos=add_eos)

    if len(train_tokens) < block_size + 1:
        raise ValueError(
            f"training split has {len(train_tokens)} tokens; "
            f"need at least {block_size + 1} for block_size={block_size}"
        )
    train_dataset = TokenBlockDataset(list(train_tokens), block_size, stride)

    def optional_dataset(tokens: tuple[int, ...]) -> TokenBlockDataset | None:
        if len(tokens) < block_size + 1:
            return None
        return TokenBlockDataset(list(tokens), block_size, stride)

    return TokenizedSplits(
        train_tokens=train_tokens,
        validation_tokens=validation_tokens,
        test_tokens=test_tokens,
        train_dataset=train_dataset,
        validation_dataset=optional_dataset(validation_tokens),
        test_dataset=optional_dataset(test_tokens),
    )


def build_data_loaders(
    tokenized: TokenizedSplits,
    *,
    batch_size: int,
    seed: int = 42,
) -> TrainingDataLoaders:
    """Build reproducible loaders: shuffle training only, preserve eval order."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return TrainingDataLoaders(
        train=DataLoader(
            tokenized.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        ),
        validation=(
            DataLoader(tokenized.validation_dataset, batch_size=batch_size, shuffle=False)
            if tokenized.validation_dataset is not None
            else None
        ),
        test=(
            DataLoader(tokenized.test_dataset, batch_size=batch_size, shuffle=False)
            if tokenized.test_dataset is not None
            else None
        ),
    )


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> Path:
    """Persist the exact tokenizer used to create model token IDs."""
    destination = Path(path)
    tokenizer.save(destination)
    return destination

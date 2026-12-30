"""Prepare a tokenizer and tokenized loaders from the M6 corpus pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.training.corpus import load_documents, split_documents
from simba_core.training.pipeline import (
    build_data_loaders,
    build_tokenized_splits,
    save_tokenizer,
    train_tokenizer,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a SIMBA tokenizer on the training split and validate token batches."
    )
    parser.add_argument("inputs", nargs="+", help="UTF-8 TXT, JSON or JSONL files/directories")
    parser.add_argument("--tokenizer-output", type=Path, default=Path("artifacts/simba_tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    documents, blank_records = load_documents(args.inputs)
    splits = split_documents(
        documents,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        blank_records_removed=blank_records,
    )
    tokenizer = train_tokenizer(
        splits.train,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    tokenized = build_tokenized_splits(
        splits,
        tokenizer,
        block_size=args.block_size,
        stride=args.stride,
    )
    loaders = build_data_loaders(tokenized, batch_size=args.batch_size, seed=args.seed)
    save_tokenizer(tokenizer, args.tokenizer_output)
    print(
        f"documents: train={len(splits.train)} validation={len(splits.validation)} "
        f"test={len(splits.test)}"
    )
    print(
        f"tokens: train={len(tokenized.train_tokens)} "
        f"validation={len(tokenized.validation_tokens)} test={len(tokenized.test_tokens)}"
    )
    print(
        f"windows: train={len(tokenized.train_dataset)} "
        f"validation={len(tokenized.validation_dataset) if tokenized.validation_dataset else 0} "
        f"test={len(tokenized.test_dataset) if tokenized.test_dataset else 0}"
    )
    print(
        f"loaders: train_batches={len(loaders.train)} "
        f"validation_batches={len(loaders.validation) if loaders.validation else 0} "
        f"test_batches={len(loaders.test) if loaders.test else 0}"
    )
    print(f"tokenizer_vocab_size={tokenizer.vocab_size}")
    print(f"tokenizer={args.tokenizer_output}")


if __name__ == "__main__":
    main()

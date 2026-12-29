"""Command-line entry point for the deterministic M6 training pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import Tokenizer
from simba_core.training.corpus import (
    build_manifest,
    load_documents,
    split_documents,
    write_manifest,
)
from simba_core.training.loop import TrainingConfig, train_model
from simba_core.training.pipeline import build_tokenized_splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SIMBA from deterministic, leakage-aware corpus splits.")
    parser.add_argument("corpus", type=Path, help="directory containing UTF-8 TXT, JSON or JSONL files")
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer trained on this corpus's training split")
    parser.add_argument("--output", type=Path, default=Path("artifacts/simba_checkpoint.pt"))
    parser.add_argument("--dataset-manifest", type=Path, default=Path("artifacts/dataset-manifest.json"))
    parser.add_argument("--resume-from", type=Path, help="resume from a training checkpoint")
    parser.add_argument("--epochs", type=int, default=1, help="total target epoch count")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = Tokenizer.load(args.tokenizer)
    documents, blank_records = load_documents([args.corpus])
    splits = split_documents(
        documents,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        blank_records_removed=blank_records,
    )
    manifest = build_manifest(
        splits,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )
    write_manifest(args.dataset_manifest, manifest)
    tokenized = build_tokenized_splits(
        splits,
        tokenizer,
        block_size=args.block_size,
    )
    model = SIMBATransformer(
        ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=args.block_size,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.heads,
        )
    )
    history = train_model(
        model,
        tokenized.train_dataset,
        tokenized.validation_dataset,
        config=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
        ),
        checkpoint_path=args.output,
        resume_from=args.resume_from,
        data_fingerprint=str(manifest["dataset_sha256"]),
    )
    for row in history:
        print(
            f"epoch={row['epoch']} step={row['step']} "
            f"train_loss={row['train_loss']:.4f} "
            f"train_perplexity={row['train_perplexity']:.4f} "
            f"validation_loss={row['validation_loss']} "
            f"validation_perplexity={row['validation_perplexity']} "
            f"learning_rate={row['learning_rate']:.8f}"
        )
    print(
        f"split_documents: train={len(splits.train)} "
        f"validation={len(splits.validation)} test={len(splits.test)}"
    )
    print(
        f"split_windows: train={len(tokenized.train_dataset)} "
        f"validation={len(tokenized.validation_dataset) if tokenized.validation_dataset else 0} "
        f"test={len(tokenized.test_dataset) if tokenized.test_dataset else 0}"
    )
    print(f"Dataset manifest saved to {args.dataset_manifest}")
    print(f"Checkpoint saved to {args.output}")


if __name__ == "__main__":
    main()

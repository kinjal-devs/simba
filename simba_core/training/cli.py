"""Command-line entry point for a tiny end-to-end SIMBA training run."""

from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import EOS_ID, Tokenizer
from simba_core.tokenizer.corpus import (
    deduplicate_documents,
    load_text_documents,
    split_documents,
)
from simba_core.training import TokenBlockDataset, TrainingConfig, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a small SIMBA decoder-only Transformer.")
    parser.add_argument("corpus", type=Path, help="directory containing UTF-8 .txt files")
    parser.add_argument("--tokenizer", type=Path, required=True, help="M1 tokenizer JSON file")
    parser.add_argument("--output", type=Path, default=Path("artifacts/simba_checkpoint.pt"))
    parser.add_argument("--best-checkpoint", type=Path, help="save the lowest validation-loss checkpoint")
    parser.add_argument("--resume-from", type=Path, help="resume from a training checkpoint")
    parser.add_argument("--epochs", type=int, default=1, help="total target epoch count")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = Tokenizer.load(args.tokenizer)
    documents = deduplicate_documents(load_text_documents([args.corpus]))
    if not documents:
        raise SystemExit("No non-empty UTF-8 text documents found.")
    training_docs, validation_docs = split_documents(documents, validation_fraction=0.05)
    if not training_docs:
        training_docs, validation_docs = documents, []

    def encode_documents(items: list[str]) -> list[int]:
        tokens: list[int] = []
        for document in items:
            tokens.extend(tokenizer.encode(document))
            tokens.append(EOS_ID)
        return tokens

    train_tokens = encode_documents(training_docs)
    validation_tokens = encode_documents(validation_docs)
    if len(train_tokens) < args.block_size + 1:
        raise SystemExit(
            f"Training corpus has {len(train_tokens)} tokens; "
            f"need at least {args.block_size + 1} for block size {args.block_size}."
        )
    train_data = TokenBlockDataset(train_tokens, args.block_size)
    validation_data = (
        TokenBlockDataset(validation_tokens, args.block_size)
        if len(validation_tokens) >= args.block_size + 1
        else None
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
        train_data,
        validation_data,
        config=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            device=args.device,
        ),
        checkpoint_path=args.output,
        resume_from=args.resume_from,
        best_checkpoint_path=args.best_checkpoint,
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
    print(f"Checkpoint saved to {args.output}")


if __name__ == "__main__":
    main()

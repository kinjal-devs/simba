"""Supervised fine-tuning from local JSONL instruction/response records."""
from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.tokenizer import Tokenizer
from simba_core.training.checkpoint import load_checkpoint
from simba_core.training.loop import TrainingConfig, train_model
from simba_core.training.m6 import InstructionDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a SIMBA checkpoint on local JSONL.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("instructions", type=Path)
    parser.add_argument("--validation-instructions", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/simba-instruct.pt"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, _ = load_checkpoint(args.checkpoint, map_location=args.device)
    tokenizer = Tokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise SystemExit("tokenizer vocabulary does not match checkpoint model")
    dataset = InstructionDataset.from_jsonl(args.instructions, tokenizer, model.config.context_length)
    validation_dataset = (
        InstructionDataset.from_jsonl(args.validation_instructions, tokenizer, model.config.context_length)
        if args.validation_instructions is not None else None
    )
    history = train_model(model, dataset, validation_dataset, config=TrainingConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed, gradient_accumulation_steps=args.gradient_accumulation_steps, early_stopping_patience=args.early_stopping_patience, early_stopping_min_delta=args.early_stopping_min_delta, device=args.device), checkpoint_path=args.output)
    for row in history:
        print(f"epoch={row['epoch']} step={row['step']} train_loss={row['train_loss']:.4f} train_perplexity={row['train_perplexity']:.4f}")
    print(f"fine_tuned_checkpoint={args.output}")

if __name__ == "__main__":
    main()
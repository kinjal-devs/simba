"""CLI for bounded-memory Hugging Face streaming pretraining."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.training.streaming import (
    StreamingTokenBlocks,
    evaluate_streaming_model,
    open_huggingface_stream,
    sample_stream_for_tokenizer,
    train_streaming_model,
)
from simba_core.tokenizer import BPETrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SIMBA from a bounded Hugging Face dataset stream."
    )
    parser.add_argument("--dataset", default="PleIAs/English-PD")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--tokenizer-output", type=Path, default=Path("artifacts/stream_tokenizer.json"))
    parser.add_argument("--checkpoint-output", type=Path, default=Path("artifacts/stream_checkpoint.pt"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--sample-documents", type=int, default=500)
    parser.add_argument("--sample-max-chars", type=int, default=10_000)
    parser.add_argument("--sample-total-chars", type=int, default=250_000)
    parser.add_argument("--validation-documents", type=int, default=100)
    parser.add_argument("--max-documents", type=int, default=10_000)
    parser.add_argument("--max-chars-per-document", type=int, default=50_000)
    parser.add_argument("--max-total-chars", type=int, default=10_000_000)
    parser.add_argument("--chunk-chars", type=int, default=8_192)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--shuffle-buffer", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.validation_documents < 1:
        raise SystemExit("--validation-documents must be positive")
    if args.heads < 1 or args.d_model % args.heads:
        raise SystemExit("--d-model must be divisible by --heads")

    torch.manual_seed(args.seed)
    stream = open_huggingface_stream(
        args.dataset, split=args.split, shuffle_buffer=args.shuffle_buffer, seed=args.seed
    )
    validation_stream = stream.take(args.validation_documents)
    training_stream = stream.skip(args.validation_documents)

    tokenizer_sample = sample_stream_for_tokenizer(
        training_stream,
        text_column=args.text_column,
        max_documents=args.sample_documents,
        max_chars_per_document=args.sample_max_chars,
        max_total_chars=args.sample_total_chars,
    )
    if not tokenizer_sample:
        raise SystemExit(f"No usable text found in column {args.text_column!r}.")
    tokenizer = BPETrainer(vocab_size=args.vocab_size).train(tokenizer_sample)
    tokenizer.save(args.tokenizer_output)

    training_data = StreamingTokenBlocks(
        training_stream,
        tokenizer,
        block_size=args.block_size,
        text_column=args.text_column,
        max_documents=args.max_documents,
        max_chars_per_document=args.max_chars_per_document,
        max_total_chars=args.max_total_chars,
        chunk_chars=args.chunk_chars,
        max_examples=args.max_steps * args.batch_size,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
    )
    validation_data = StreamingTokenBlocks(
        validation_stream,
        tokenizer,
        block_size=args.block_size,
        text_column=args.text_column,
        max_documents=args.validation_documents,
        max_chars_per_document=args.max_chars_per_document,
        max_total_chars=args.max_total_chars,
        chunk_chars=args.chunk_chars,
        max_examples=max(args.batch_size * 20, args.batch_size),
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed + 1,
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
    report = train_streaming_model(
        model,
        training_data,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        checkpoint_path=args.checkpoint_output,
    )
    validation_loss = evaluate_streaming_model(
        model, validation_data, max_batches=20, batch_size=args.batch_size, device=args.device
    )
    print(f"Dataset: {args.dataset} [{args.split}]")
    print(f"Tokenizer vocabulary: {tokenizer.vocab_size}")
    print(f"Tokenizer sample: {len(tokenizer_sample)} documents")
    print(f"Validation documents reserved: {args.validation_documents}")
    print(f"Training: {report['steps']} steps; mean batch loss={report['mean_batch_loss']:.4f}")
    print(f"Validation loss: {validation_loss}")
    print(f"Tokenizer saved: {args.tokenizer_output}")
    print(f"Checkpoint saved: {args.checkpoint_output}")


if __name__ == "__main__":
    main()

"""Command-line entry point for training a SIMBA tokenizer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .bpe import BPETrainer
from .corpus import deduplicate_documents, load_text_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SIMBA byte-level BPE tokenizer.")
    parser.add_argument("inputs", nargs="+", help="UTF-8 .txt files or directories")
    parser.add_argument("--output", required=True, help="Output tokenizer JSON path")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    documents = deduplicate_documents(load_text_documents(args.inputs))
    tokenizer = BPETrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    ).train(documents)
    output = Path(args.output)
    tokenizer.save(output)
    print(
        f"Saved {tokenizer.vocab_size} tokens "
        f"({len(tokenizer.merges)} merges) to {output}"
    )


if __name__ == "__main__":
    main()

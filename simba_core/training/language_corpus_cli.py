"""CLI for preparing a local TinyStories-compatible English corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.training.language_corpus import prepare_story_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize/filter/deduplicate local English story JSON or JSONL files."
    )
    parser.add_argument("inputs", nargs="+", help="Local JSON/JSONL files or directories")
    parser.add_argument("--output", type=Path, required=True, help="Prepared JSONL output")
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--min-letter-ratio", type=float, default=0.35)
    args = parser.parse_args()
    report = prepare_story_corpus(
        args.inputs,
        args.output,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        min_letter_ratio=args.min_letter_ratio,
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    print(f"prepared_corpus={args.output}")


if __name__ == "__main__":
    main()

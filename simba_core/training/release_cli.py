"""CLI to package a SIMBA release candidate."""
from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.training.release import create_release_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a SIMBA model release candidate.")
    parser.add_argument("model", type=Path, help=".simba model artifact")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--model-card", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/simba-release.zip"))
    args = parser.parse_args()
    result = create_release_bundle(
        args.model, args.tokenizer, args.output,
        evaluation_report=args.evaluation, model_card_path=args.model_card,
    )
    print(f"release_candidate={result} bytes={result.stat().st_size}")


if __name__ == "__main__":
    main()

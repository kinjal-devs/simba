"""Run a fixed prompt suite against a SIMBA checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.training.language_evaluation import evaluate_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SIMBA generated English on a fixed prompt suite.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompts", type=Path, help="JSONL records with prompt and optional category")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, default=Path("artifacts/language-generation-report.json"))
    args = parser.parse_args()
    report = evaluate_generation(
        args.checkpoint,
        args.tokenizer,
        args.prompts,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["diagnostics"], indent=2, sort_keys=True))
    print(f"report={args.report}")


if __name__ == "__main__":
    main()

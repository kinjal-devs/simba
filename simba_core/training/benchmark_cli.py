"""CLI for running a local reference-answer generation benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.training.benchmark import load_benchmark, run_benchmark
from simba_core.training.m6 import write_evaluation_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a SIMBA checkpoint on JSONL prompts.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("examples", type=Path, help="JSONL with prompt and reference fields")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark.json"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = run_benchmark(
        args.checkpoint, args.tokenizer, load_benchmark(args.examples),
        max_new_tokens=args.max_new_tokens, device=args.device,
    )
    write_evaluation_report(report, args.output)
    print(f"examples={report['examples']}")
    print(f"exact_match_accuracy={report['exact_match_accuracy']:.4f}")
    print(f"mean_token_f1={report['mean_token_f1']:.4f}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()

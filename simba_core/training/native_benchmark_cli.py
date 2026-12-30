"""CLI for measuring the native SIMBA generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.training.native_benchmark import benchmark_native_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark native SIMBA generation.")
    parser.add_argument("executable", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m8-native-benchmark.json"))
    args = parser.parse_args()
    report = benchmark_native_generation(
        args.executable,
        args.model,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        repeats=args.repeats,
        timeout_seconds=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"runs={report['runs']}")
    print(f"mean_latency_seconds={report['mean_latency_seconds']:.6f}")
    print(f"empty_outputs={report['empty_outputs']}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()

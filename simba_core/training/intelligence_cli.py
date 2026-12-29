"""CLI for auditing a saved SIMBA generation benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from simba_core.training.intelligence import diagnose_generation_report, write_diagnostics_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="JSON output produced by simba-benchmark")
    parser.add_argument("--output", type=Path, default=Path("build/m8-diagnostics.json"))
    parser.add_argument("--max-empty-fraction", type=float, default=0.10)
    parser.add_argument("--max-repetition-ratio", type=float, default=0.80)
    args = parser.parse_args(argv)

    try:
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        if not isinstance(benchmark, dict):
            raise ValueError("benchmark root must be a JSON object")
        report = diagnose_generation_report(
            benchmark,
            max_empty_fraction=args.max_empty_fraction,
            max_repetition_ratio=args.max_repetition_ratio,
        )
        write_diagnostics_report(report, args.output)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(f"simba-diagnose-generation: {exc}", file=sys.stderr)
        return 2

    print(json.dumps({
        "output": str(args.output),
        "examples": report["examples"],
        "passed": report["passed"],
        "warnings": report["warnings"],
    }, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

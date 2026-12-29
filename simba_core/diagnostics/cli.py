"""Command-line interface for SIMBA self-diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.diagnostics.coverage import measure_coverage_in_temporary_workspace
from simba_core.diagnostics.history import record_report
from simba_core.diagnostics.inspector import inspect_project, write_report
from simba_core.diagnostics.investigator import investigate_report
from simba_core.diagnostics.test_gaps import analyze_test_gaps
from simba_core.diagnostics.verification import verify_in_temporary_workspace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect and verify a SIMBA checkout.")
    parser.add_argument("--root", default=".", help="SIMBA repository root")
    parser.add_argument("--report", default=".simba/diagnostics/latest.json")
    parser.add_argument("--history", default=".simba/diagnostics/history.json")
    parser.add_argument("--verify", action="store_true", help="Run pytest in a disposable copy")
    parser.add_argument(
        "--investigate", action="store_true", help="Explain findings and test failures"
    )
    parser.add_argument("--test-gaps", action="store_true", help="Analyze likely missing tests")
    parser.add_argument(
        "--coverage", action="store_true", help="Measure dynamic line and branch coverage"
    )
    parser.add_argument("--timeout", type=int, default=300)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.root).resolve()
    report = inspect_project(root)
    history = record_report(report, root / args.history)
    report["history"] = history
    if args.verify:
        report["verification"] = verify_in_temporary_workspace(
            root, timeout_seconds=args.timeout
        )
    if args.test_gaps:
        report["test_gap_analysis"] = analyze_test_gaps(root)
    if args.coverage:
        report["coverage_analysis"] = measure_coverage_in_temporary_workspace(
            root, timeout_seconds=args.timeout
        )
    if args.investigate:
        report["investigation"] = investigate_report(
            report, history_path=root / args.history
        )
    output = write_report(report, root / args.report)
    print(json.dumps(report, indent=2))
    print(f"Report saved to {output}")
    return 0 if not any(
        item["severity"] == "error" for item in report["findings"]
    ) and report.get("verification", {}).get("status") not in {"failed", "timeout"} and (
        report.get("coverage_analysis", {}).get("status")
        not in {"failed", "timeout", "tests_failed"}
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())

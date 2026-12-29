"""CLI for M8 corpus leakage, tokenizer and task-sliced capability audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from simba_core.tokenizer import Tokenizer
from simba_core.training.capability import (
    audit_contamination,
    audit_tokenizer_coverage,
    summarize_capability_tasks,
)
from simba_core.training.corpus import load_documents
from simba_core.training.m6 import write_evaluation_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit held-out corpus leakage, tokenizer coverage and benchmark tasks."
    )
    parser.add_argument("--training-corpus", type=Path, required=True)
    parser.add_argument("--evaluation-corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--ngram-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m8-capability-audit.json"))
    args = parser.parse_args()

    training, _ = load_documents([args.training_corpus])
    evaluation, _ = load_documents([args.evaluation_corpus])
    tokenizer = Tokenizer.load(args.tokenizer)
    report: dict[str, Any] = {
        "format": "simba-m8-capability-audit",
        "version": 1,
        "contamination": audit_contamination(
            [document.text for document in training],
            [document.text for document in evaluation],
            ngram_size=args.ngram_size,
        ),
        "tokenizer": audit_tokenizer_coverage(
            [document.text for document in evaluation], tokenizer
        ),
    }
    if args.benchmark_report is not None:
        benchmark = json.loads(args.benchmark_report.read_text(encoding="utf-8"))
        if not isinstance(benchmark, dict):
            raise TypeError("benchmark report root must be a JSON object")
        report["capability_tasks"] = summarize_capability_tasks(benchmark)
    write_evaluation_report(report, args.output)
    print(f"training_documents={len(training)}")
    print(f"evaluation_documents={len(evaluation)}")
    print(f"exact_contamination_matches={report['contamination']['exact_duplicate_count']}")
    print(f"tokenizer_roundtrip_all={report['tokenizer']['roundtrip_all']}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()

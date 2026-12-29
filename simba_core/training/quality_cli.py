"""CLI for corpus quality and leakage auditing."""
from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.tokenizer import Tokenizer
from simba_core.training.corpus import load_documents, split_documents
from simba_core.training.quality import audit_dataset, write_quality_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a SIMBA corpus and optional tokenizer.")
    parser.add_argument("inputs", nargs="+", help="Local TXT, JSON or JSONL files/directories")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/quality-audit.json"))
    args = parser.parse_args()
    documents, blanks = load_documents(args.inputs)
    splits = split_documents(
        documents,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        blank_records_removed=blanks,
    )
    tokenizer = Tokenizer.load(args.tokenizer) if args.tokenizer else None
    report = audit_dataset(documents, splits, tokenizer=tokenizer)
    write_quality_report(report, args.output)
    print(f"quality_audit_passed={report['passed']}")
    print(f"documents={report['input']['documents']} bytes={report['input']['utf8_bytes']}")
    print(f"validation={report['splits']['validation']['documents']} test={report['splits']['test']['documents']}")
    print(f"warnings={len(report['warnings'])}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()

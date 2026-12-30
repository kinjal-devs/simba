"""CLI for deterministic SIMBA dataset preparation."""
from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.training.corpus import (
    build_manifest,
    load_documents,
    split_documents,
    write_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and fingerprint a SIMBA training corpus.")
    parser.add_argument("inputs", nargs="+", help="UTF-8 .txt, .json or .jsonl files/directories")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/dataset-manifest.json"))
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    documents, blank_records = load_documents(args.inputs)
    splits = split_documents(
        documents,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        blank_records_removed=blank_records,
    )
    manifest = build_manifest(
        splits,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )
    write_manifest(args.manifest, manifest)
    counts = manifest["counts"]
    print(
        f"train={counts['train']} validation={counts['validation']} "
        f"test={counts['test']} duplicates_removed={splits.duplicates_removed} "
        f"blank_records_removed={blank_records}"
    )
    print(f"dataset_sha256={manifest['dataset_sha256']}")
    print(f"manifest={args.manifest}")


if __name__ == "__main__":
    main()

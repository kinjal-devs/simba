"""Evaluate a checkpoint on the deterministic validation or test split."""
from __future__ import annotations

import argparse
from pathlib import Path

from simba_core.tokenizer import Tokenizer
from simba_core.training.checkpoint import load_checkpoint
from simba_core.training.corpus import load_documents, split_documents
from simba_core.training.m6 import evaluate_model, write_evaluation_report
from simba_core.training.pipeline import build_tokenized_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SIMBA checkpoint on held-out data.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--report", type=Path, default=Path("artifacts/evaluation.json"))
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, _ = load_checkpoint(args.checkpoint, map_location=args.device)
    tokenizer = Tokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise SystemExit("tokenizer vocabulary does not match checkpoint model")
    documents, blanks = load_documents([args.corpus])
    splits = split_documents(documents, validation_fraction=args.validation_fraction, test_fraction=args.test_fraction, blank_records_removed=blanks)
    tokens = build_tokenized_splits(splits, tokenizer, block_size=model.config.context_length)
    dataset = tokens.validation_dataset if args.split == "validation" else tokens.test_dataset
    if dataset is None:
        raise SystemExit(f"{args.split} split has too few tokens for evaluation")
    report = evaluate_model(model, dataset, batch_size=args.batch_size, device=args.device)
    report.update({"split": args.split, "checkpoint": str(args.checkpoint)})
    write_evaluation_report(report, args.report)
    print(f"split={args.split} loss={report['loss']} perplexity={report['perplexity']} tokens={report['token_count']}")
    print(f"report={args.report}")

if __name__ == "__main__":
    main()
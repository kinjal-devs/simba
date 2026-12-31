"""One-command bootstrap for a real, trainable SIMBA language model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.export.binary import export_checkpoint
from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.training.corpus import build_manifest, load_documents, split_documents
from simba_core.training.loop import TrainingConfig, train_model
from simba_core.training.m6 import evaluate_model
from simba_core.training.pipeline import build_tokenized_splits, save_tokenizer, train_tokenizer


def bootstrap_model(
    corpus: str | Path,
    output_dir: str | Path,
    *,
    vocab_size: int = 512,
    block_size: int = 64,
    batch_size: int = 2,
    d_model: int = 64,
    layers: int = 2,
    heads: int = 4,
    epochs: int = 1,
    learning_rate: float = 3e-4,
    validation_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, object]:
    """Create and train the smallest complete SIMBA model pipeline."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    documents, blank_count = load_documents([corpus])
    splits = split_documents(
        documents,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        blank_records_removed=blank_count,
    )
    tokenizer = train_tokenizer(splits.train, vocab_size=vocab_size)
    tokenizer_path = save_tokenizer(tokenizer, output / "tokenizer.json")
    tokenized = build_tokenized_splits(splits, tokenizer, block_size=block_size)
    model = SIMBATransformer(
        ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=block_size,
            d_model=d_model,
            n_layers=layers,
            n_heads=heads,
            n_kv_heads=heads,
        )
    )
    manifest = build_manifest(
        splits,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )
    checkpoint_path = output / "model.pt"
    best_path = output / "model-best.pt" if tokenized.validation_dataset is not None else None
    history = train_model(
        model,
        tokenized.train_dataset,
        tokenized.validation_dataset,
        config=TrainingConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
        ),
        checkpoint_path=checkpoint_path,
        best_checkpoint_path=best_path,
        data_fingerprint=str(manifest["dataset_sha256"]),
    )
    evaluation: dict[str, object] | None = None
    if tokenized.test_dataset is not None:
        evaluation = evaluate_model(
            model, tokenized.test_dataset, batch_size=batch_size, device=device
        )
        (output / "test-evaluation.json").write_text(
            json.dumps(evaluation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    artifact_path = export_checkpoint(
        checkpoint_path, tokenizer_path, output / "model.simba"
    )
    (output / "dataset-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "tokenizer": str(tokenizer_path),
        "checkpoint": str(checkpoint_path),
        "artifact": str(artifact_path),
        "vocab_size": tokenizer.vocab_size,
        "training_documents": len(splits.train),
        "validation_documents": len(splits.validation),
        "test_documents": len(splits.test),
        "history": history,
        "test_evaluation": evaluation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build, train and export a minimum-viable SIMBA language model."
    )
    parser.add_argument("corpus", type=Path, help="local TXT, JSON or JSONL corpus")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/simba-mvp"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = bootstrap_model(
        args.corpus,
        args.output_dir,
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        batch_size=args.batch_size,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        device=args.device,
    )
    print(f"SIMBA model created: {result['artifact']}")
    print(f"Tokenizer vocabulary: {result['vocab_size']}")
    print(f"Training documents: {result['training_documents']}")
    print(f"Training history: {result['history']}")
    if result["test_evaluation"] is None:
        print("Held-out test: not available (no sufficiently large test split)")
    else:
        print(f"Held-out test: {result['test_evaluation']}")


if __name__ == "__main__":
    main()

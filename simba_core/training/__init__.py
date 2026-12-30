"""SIMBA training utilities; corpus preparation stays usable without PyTorch."""

from simba_core.training.corpus import (
    DatasetSplits,
    Document,
    build_manifest,
    load_documents,
    split_documents,
    write_manifest,
)

__all__ = [
    "DatasetSplits",
    "Document",
    "build_manifest",
    "load_documents",
    "split_documents",
    "write_manifest",
]

try:
    from simba_core.training.benchmark import load_benchmark, run_benchmark
    from simba_core.training.data import TokenBlockDataset
    from simba_core.training.experiments import best_experiment, record_experiment
    from simba_core.training.generation import generate_tokens
    from simba_core.training.loop import TrainingConfig, train_model, train_one_step
    from simba_core.training.m6 import (
        InstructionDataset,
        evaluate_checkpoint,
        evaluate_model,
        write_evaluation_report,
    )
    from simba_core.training.pipeline import (
        TokenizedSplits,
        TrainingDataLoaders,
        build_data_loaders,
        build_tokenized_splits,
        save_tokenizer,
        train_tokenizer,
    )
    from simba_core.training.quality import audit_dataset, write_quality_report
    from simba_core.training.release import create_release_bundle
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
else:
    __all__ += [
        "InstructionDataset",
        "TokenBlockDataset",
        "TokenizedSplits",
        "TrainingConfig",
        "TrainingDataLoaders",
        "audit_dataset",
        "best_experiment",
        "build_data_loaders",
        "build_tokenized_splits",
        "create_release_bundle",
        "evaluate_checkpoint",
        "evaluate_model",
        "generate_tokens",
        "load_benchmark",
        "record_experiment",
        "run_benchmark",
        "save_tokenizer",
        "train_model",
        "train_one_step",
        "train_tokenizer",
        "write_evaluation_report",
        "write_quality_report",
    ]

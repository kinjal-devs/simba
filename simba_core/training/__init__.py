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
    from simba_core.training.data import TokenBlockDataset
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
        "build_data_loaders",
        "build_tokenized_splits",
        "evaluate_checkpoint",
        "evaluate_model",
        "generate_tokens",
        "save_tokenizer",
        "train_model",
        "train_one_step",
        "train_tokenizer",
        "write_evaluation_report",
    ]

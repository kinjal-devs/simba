"""SIMBA training and reference-generation utilities."""

from simba_core.training.corpus import (
    DatasetSplits,
    Document,
    build_manifest,
    load_documents,
    split_documents,
    write_manifest,
)
from simba_core.training.data import TokenBlockDataset
from simba_core.training.generation import generate_tokens
from simba_core.training.loop import TrainingConfig, train_model, train_one_step

__all__ = [
    "DatasetSplits",
    "Document",
    "TokenBlockDataset",
    "TrainingConfig",
    "build_manifest",
    "generate_tokens",
    "load_documents",
    "split_documents",
    "train_model",
    "train_one_step",
    "write_manifest",
]

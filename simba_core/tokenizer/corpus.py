"""Small, deterministic helpers for loading and splitting text corpora."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path


def load_text_documents(paths: Iterable[str | Path]) -> list[str]:
    """Load UTF-8 .txt files; directory traversal and output order are stable."""
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(candidate for candidate in path.rglob("*.txt") if candidate.is_file())
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)

    documents: list[str] = []
    for path in sorted(set(files), key=lambda item: item.as_posix()):
        if path.suffix.lower() != ".txt":
            raise ValueError(f"only .txt corpus files are supported: {path}")
        documents.append(path.read_text(encoding="utf-8"))
    return documents


def deduplicate_documents(documents: Iterable[str]) -> list[str]:
    """Remove exact duplicate and whitespace-only documents, preserving first occurrence."""
    unique: list[str] = []
    seen: set[str] = set()
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("documents must contain strings")
        if not document.strip() or document in seen:
            continue
        seen.add(document)
        unique.append(document)
    return unique


def split_documents(
    documents: Iterable[str], *, validation_fraction: float = 0.05
) -> tuple[list[str], list[str]]:
    """Split deterministically by document hash, without random global state."""
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in the range [0, 1)")
    training: list[str] = []
    validation: list[str] = []
    threshold = int(validation_fraction * (1 << 64))
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("documents must contain strings")
        digest = hashlib.sha256(document.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], byteorder="big")
        (validation if bucket < threshold else training).append(document)
    return training, validation

"""Deterministic, local-first corpus preparation for SIMBA training.

Supported inputs are UTF-8 .txt, .json and .jsonl files. JSON records may be
strings or objects with a string "text" field. No network access is performed.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """A normalized text document with source provenance."""
    source: str
    text: str
    sha256: str


@dataclass(frozen=True)
class DatasetSplits:
    train: tuple[Document, ...]
    validation: tuple[Document, ...]
    test: tuple[Document, ...]
    duplicates_removed: int
    blank_records_removed: int


def normalize_text(value: str) -> str:
    """Normalize Unicode and line endings without rewriting internal spacing."""
    if not isinstance(value, str):
        raise TypeError("document text must be a string")
    return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _extract_text(value: object, location: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return value["text"]
    raise ValueError(f"{location}: expected a string or an object with a string 'text' field")


def _read_jsonl(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON: {exc.msg}") from exc
        location = f"{path.name}:{line_number}"
        records.append((location, _extract_text(value, location)))
    return records


def _read_json(path: Path) -> list[tuple[str, str]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: invalid JSON: {exc.msg}") from exc
    values = value if isinstance(value, list) else [value]
    return [
        (f"{path.name}:{index + 1}", _extract_text(item, f"{path.name}:{index + 1}"))
        for index, item in enumerate(values)
    ]


def load_documents(inputs: Iterable[str | Path]) -> tuple[list[Document], int]:
    """Load supported local files in stable order; return documents and blank count."""
    files: set[Path] = set()
    for raw_input in inputs:
        path = Path(raw_input)
        if path.is_dir():
            files.update(candidate for candidate in path.rglob("*") if candidate.is_file())
        elif path.is_file():
            files.add(path)
        else:
            raise FileNotFoundError(path)

    documents: list[Document] = []
    blank_records = 0
    for path in sorted(files, key=lambda item: item.as_posix()):
        suffix = path.suffix.lower()
        if suffix == ".txt":
            records = [(path.name, path.read_text(encoding="utf-8"))]
        elif suffix == ".json":
            records = _read_json(path)
        elif suffix == ".jsonl":
            records = _read_jsonl(path)
        else:
            continue
        for source, raw_text in records:
            text = normalize_text(raw_text)
            if not text:
                blank_records += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            documents.append(Document(source=source, text=text, sha256=digest))

    if not documents:
        raise ValueError("no non-empty documents found in supported .txt, .json or .jsonl files")
    return documents, blank_records


def deduplicate_documents(documents: Iterable[Document]) -> tuple[list[Document], int]:
    """Remove exact normalized duplicates, preserving the first source occurrence."""
    unique: list[Document] = []
    seen: set[str] = set()
    duplicates = 0
    for document in documents:
        if document.sha256 in seen:
            duplicates += 1
            continue
        seen.add(document.sha256)
        unique.append(document)
    return unique, duplicates


def split_documents(
    documents: Iterable[Document],
    *,
    validation_fraction: float = 0.05,
    test_fraction: float = 0.05,
    blank_records_removed: int = 0,
) -> DatasetSplits:
    """Assign whole documents deterministically by content hash."""
    if not math.isfinite(validation_fraction) or not math.isfinite(test_fraction):
        raise ValueError("split fractions must be finite")
    if validation_fraction < 0 or test_fraction < 0:
        raise ValueError("split fractions cannot be negative")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1")
    if isinstance(blank_records_removed, bool) or not isinstance(blank_records_removed, int) or blank_records_removed < 0:
        raise ValueError("blank_records_removed must be a non-negative integer")

    unique, duplicates = deduplicate_documents(documents)
    train: list[Document] = []
    validation: list[Document] = []
    test: list[Document] = []
    validation_cutoff = int(validation_fraction * (1 << 64))
    test_cutoff = int((validation_fraction + test_fraction) * (1 << 64))
    for document in unique:
        bucket = int(document.sha256[:16], 16)
        if bucket < validation_cutoff:
            validation.append(document)
        elif bucket < test_cutoff:
            test.append(document)
        else:
            train.append(document)

    if unique and not train:
        selected = min(validation + test, key=lambda item: item.sha256)
        validation = [item for item in validation if item != selected]
        test = [item for item in test if item != selected]
        train.append(selected)

    return DatasetSplits(
        train=tuple(train),
        validation=tuple(validation),
        test=tuple(test),
        duplicates_removed=duplicates,
        blank_records_removed=blank_records_removed,
    )


def build_manifest(
    splits: DatasetSplits,
    *,
    validation_fraction: float = 0.05,
    test_fraction: float = 0.05,
) -> dict[str, object]:
    """Build a stable, JSON-serializable dataset provenance manifest."""
    groups = {"train": splits.train, "validation": splits.validation, "test": splits.test}
    fingerprint_rows = [
        f"{name}:{document.sha256}"
        for name, group in groups.items()
        for document in sorted(group, key=lambda item: item.sha256)
    ]
    digest = hashlib.sha256("\n".join(fingerprint_rows).encode("ascii")).hexdigest()
    return {
        "format": "simba-dataset-manifest",
        "version": 1,
        "dataset_sha256": digest,
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction,
        "duplicates_removed": splits.duplicates_removed,
        "blank_records_removed": splits.blank_records_removed,
        "documents": {
            name: [{"source": doc.source, "sha256": doc.sha256} for doc in group]
            for name, group in groups.items()
        },
        "counts": {name: len(group) for name, group in groups.items()},
    }


def write_manifest(path: str | Path, manifest: dict[str, object]) -> Path:
    """Write a manifest atomically so interrupted writes do not leave partial JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination

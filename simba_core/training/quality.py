"""Dataset and tokenizer quality audits for reproducible SIMBA experiments."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from simba_core.tokenizer import Tokenizer
from simba_core.training.corpus import DatasetSplits, Document, build_manifest


def _group_stats(documents: Sequence[Document], tokenizer: Tokenizer | None) -> dict[str, Any]:
    texts = [item.text for item in documents]
    byte_count = sum(len(text.encode("utf-8")) for text in texts)
    char_count = sum(len(text) for text in texts)
    words = [word.casefold() for text in texts for word in text.split()]
    unique_words = len(set(words))
    token_count = sum(len(tokenizer.encode(text)) for text in texts) if tokenizer else None
    return {
        "documents": len(texts),
        "characters": char_count,
        "utf8_bytes": byte_count,
        "words": len(words),
        "unique_words": unique_words,
        "lexical_diversity": unique_words / len(words) if words else None,
        "tokens": token_count,
        "tokens_per_character": token_count / char_count if token_count is not None and char_count else None,
        "bytes_per_token": byte_count / token_count if token_count else None,
        "short_documents": sum(len(text.strip()) < 40 for text in texts),
        "replacement_characters": sum(text.count("\ufffd") for text in texts),
        "control_characters": sum(
            1 for text in texts for char in text
            if ord(char) < 32 and char not in "\n\r\t"
        ),
    }


def audit_dataset(
    documents: Sequence[Document],
    splits: DatasetSplits,
    *,
    tokenizer: Tokenizer | None = None,
) -> dict[str, Any]:
    """Produce transparent corpus statistics and split-leakage checks."""
    if not documents:
        raise ValueError("cannot audit an empty corpus")
    groups = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test,
    }
    hashes = {name: {doc.sha256 for doc in group} for name, group in groups.items()}
    overlap = {
        "train_validation": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "validation_test": len(hashes["validation"] & hashes["test"]),
    }
    duplicate_counts = Counter(doc.sha256 for doc in documents)
    duplicate_groups = sum(count > 1 for count in duplicate_counts.values())
    duplicate_documents = sum(count - 1 for count in duplicate_counts.values() if count > 1)
    split_stats = {name: _group_stats(group, tokenizer) for name, group in groups.items()}
    all_stats = _group_stats(documents, tokenizer)
    warnings: list[str] = []
    if not splits.validation:
        warnings.append("validation split is empty; training choices cannot be selected on held-out validation data")
    if not splits.test:
        warnings.append("test split is empty; final held-out evaluation is not available")
    if duplicate_documents:
        warnings.append(f"{duplicate_documents} exact duplicate document(s) are present in the input")
    if any(overlap.values()):
        warnings.append("exact document leakage exists across dataset splits")
    if all_stats["short_documents"]:
        warnings.append(f"{all_stats['short_documents']} document(s) contain fewer than 40 characters")
    if all_stats["replacement_characters"]:
        warnings.append("replacement characters (U+FFFD) were found; inspect source encoding")
    if all_stats["control_characters"]:
        warnings.append("unexpected control characters were found")
    tokenizer_report = None
    if tokenizer is not None:
        roundtrip_ok = all(tokenizer.decode(tokenizer.encode(doc.text)) == doc.text for doc in documents)
        tokenizer_report = {
            "vocab_size": tokenizer.vocab_size,
            "base_byte_vocabulary": 260,
            "learned_merges": len(tokenizer.merges),
            "byte_fallback": True,
            "roundtrip_all_documents": roundtrip_ok,
            "unknown_token_count": 0,
        }
        if not roundtrip_ok:
            warnings.append("tokenizer round-trip failed for one or more documents")
    manifest = build_manifest(splits)
    return {
        "format": "simba-quality-audit",
        "version": 1,
        "dataset_sha256": manifest["dataset_sha256"],
        "input": all_stats,
        "splits": split_stats,
        "duplicates": {
            "groups": duplicate_groups,
            "documents_removed_by_deduplication": duplicate_documents,
            "splitter_duplicates_removed": splits.duplicates_removed,
            "blank_records_removed": splits.blank_records_removed,
        },
        "split_overlap": overlap,
        "tokenizer": tokenizer_report,
        "warnings": warnings,
        "passed": (
            bool(splits.validation)
            and bool(splits.test)
            and not any(overlap.values())
            and (tokenizer_report is None or tokenizer_report["roundtrip_all_documents"])
        ),
    }


def write_quality_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write a strict JSON report atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent,
            prefix=destination.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

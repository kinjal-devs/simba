"""Dataset contamination, tokenizer coverage and task-sliced capability evidence."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _normalized_words(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"\w+", normalized, flags=re.UNICODE))


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(_normalized_words(text)).encode("utf-8")).hexdigest()


def audit_contamination(
    training_texts: Iterable[str],
    evaluation_texts: Sequence[str],
    *,
    ngram_size: int = 8,
) -> dict[str, Any]:
    """Detect exact normalized duplicates and shared word n-grams.

    This is a lexical leakage screen, not semantic plagiarism detection.
    """
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 2:
        raise ValueError("ngram_size must be an integer of at least 2")
    training = list(training_texts)
    if any(not isinstance(item, str) for item in training):
        raise TypeError("training_texts must contain only strings")
    if any(not isinstance(item, str) for item in evaluation_texts):
        raise TypeError("evaluation_texts must contain only strings")

    exact_hashes = {_digest(text) for text in training if _normalized_words(text)}
    training_ngrams: set[tuple[str, ...]] = set()
    for text in training:
        words = _normalized_words(text)
        training_ngrams.update(
            tuple(words[index : index + ngram_size])
            for index in range(max(0, len(words) - ngram_size + 1))
        )

    rows: list[dict[str, Any]] = []
    for index, text in enumerate(evaluation_texts):
        words = _normalized_words(text)
        exact = bool(words) and _digest(text) in exact_hashes
        grams = [
            tuple(words[position : position + ngram_size])
            for position in range(max(0, len(words) - ngram_size + 1))
        ]
        overlaps = sum(gram in training_ngrams for gram in grams)
        rows.append({
            "index": index,
            "empty": not bool(words),
            "exact_duplicate": exact,
            "ngram_count": len(grams),
            "overlapping_ngrams": overlaps,
            "overlap_fraction": overlaps / len(grams) if grams else 0.0,
        })
    exact_count = sum(row["exact_duplicate"] for row in rows)
    return {
        "format": "simba-contamination-audit",
        "version": 1,
        "training_documents": len(training),
        "evaluation_documents": len(evaluation_texts),
        "ngram_size": ngram_size,
        "exact_duplicate_count": exact_count,
        "documents_with_ngram_overlap": sum(row["overlapping_ngrams"] > 0 for row in rows),
        "results": rows,
        "limitations": [
            "Lexical overlap only; paraphrases and semantic similarity are not detected.",
            "Common phrases can produce overlap without contamination.",
            "Review flagged examples and retain dataset provenance.",
        ],
    }


def audit_tokenizer_coverage(texts: Iterable[str], tokenizer: Any) -> dict[str, Any]:
    """Measure byte/token efficiency and exact round-trip coverage."""
    rows: list[dict[str, Any]] = []
    total_bytes = total_tokens = total_characters = 0
    failures = 0
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError("texts must contain only strings")
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded, errors="replace")
        byte_count = len(text.encode("utf-8"))
        total_bytes += byte_count
        total_tokens += len(encoded)
        total_characters += len(text)
        passed = decoded == text
        failures += not passed
        rows.append({
            "index": index,
            "utf8_bytes": byte_count,
            "characters": len(text),
            "tokens": len(encoded),
            "roundtrip": passed,
        })
    if not rows:
        raise ValueError("at least one text is required")
    return {
        "format": "simba-tokenizer-coverage",
        "version": 1,
        "documents": len(rows),
        "utf8_bytes": total_bytes,
        "characters": total_characters,
        "tokens": total_tokens,
        "bytes_per_token": total_bytes / total_tokens if total_tokens else 0.0,
        "tokens_per_character": total_tokens / total_characters if total_characters else 0.0,
        "roundtrip_failures": failures,
        "roundtrip_all": failures == 0,
        "results": rows,
    }


def summarize_capability_tasks(
    benchmark_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize exact match and token F1 by task without inferring capability."""
    results = benchmark_report.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("benchmark report must contain a non-empty results list")
    groups: dict[str, list[tuple[float, float]]] = {}
    for index, row in enumerate(results):
        if not isinstance(row, Mapping):
            raise TypeError(f"benchmark result {index} must be an object")
        task = row.get("task", "unspecified")
        exact = row.get("exact_match")
        f1 = row.get("token_f1")
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"benchmark result {index} has an invalid task")
        if not isinstance(exact, bool):
            raise ValueError(f"benchmark result {index} has an invalid exact_match")
        if isinstance(f1, bool) or not isinstance(f1, (int, float)) or not math.isfinite(f1) or not 0 <= f1 <= 1:
            raise ValueError(f"benchmark result {index} has an invalid token_f1")
        groups.setdefault(task.strip().casefold(), []).append((float(exact), float(f1)))
    by_task = {
        task: {
            "examples": len(values),
            "exact_match_accuracy": sum(item[0] for item in values) / len(values),
            "mean_token_f1": sum(item[1] for item in values) / len(values),
        }
        for task, values in sorted(groups.items())
    }
    return {
        "format": "simba-capability-task-summary",
        "version": 1,
        "examples": len(results),
        "by_task": by_task,
        "overall_exact_match_accuracy": sum(v[0] for values in groups.values() for v in values) / len(results),
        "overall_mean_token_f1": sum(v[1] for values in groups.values() for v in values) / len(results),
        "limitations": [
            "Exact match and token F1 measure reference overlap, not factuality or reasoning.",
            "Scores are meaningful only with independently sourced held-out examples.",
        ],
    }

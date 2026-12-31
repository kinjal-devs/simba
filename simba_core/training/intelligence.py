"""Generation-quality diagnostics and evidence-aware model comparisons for M8."""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def diagnose_generation_report(
    benchmark: dict[str, Any],
    *,
    max_empty_fraction: float = 0.10,
    max_repetition_ratio: float = 0.80,
) -> dict[str, Any]:
    """Audit a benchmark result for output pathologies and summarize task slices.

    Exact match and token F1 are reference-overlap metrics only, not proof
    of factuality, reasoning, or safety.
    """
    for value, name in (
        (max_empty_fraction, "max_empty_fraction"),
        (max_repetition_ratio, "max_repetition_ratio"),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    rows = benchmark.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("benchmark must contain a non-empty results list")

    empty = replacement = 0
    repeated = 0
    total_tokens = total_characters = 0
    exact_matches = 0
    f1_values: list[float] = []
    task_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"results[{index}] must be an object")
        generated = row.get("generated")
        if not isinstance(generated, str):
            raise TypeError(f"results[{index}].generated must be text")
        stripped = generated.strip()
        tokens = stripped.casefold().split()
        empty += int(not stripped)
        replacement += generated.count("\ufffd")
        total_tokens += len(tokens)
        total_characters += len(generated)
        if tokens:
            repeated += len(tokens) - len(set(tokens))
        exact_matches += int(bool(row.get("exact_match", False)))
        if "token_f1" in row:
            f1_values.append(_finite_number(row["token_f1"], f"results[{index}].token_f1"))
        task = row.get("task")
        if isinstance(task, str) and task.strip():
            task_rows[task.strip()].append(row)

    count = len(rows)
    empty_fraction = empty / count
    repetition_ratio = repeated / total_tokens if total_tokens else 0.0
    warnings = []
    if empty_fraction > max_empty_fraction:
        warnings.append("empty generation rate exceeds the configured threshold")
    if replacement:
        warnings.append("generated text contains Unicode replacement characters")
    if repetition_ratio > max_repetition_ratio:
        warnings.append("repeated-token ratio exceeds the configured threshold")
    if not f1_values:
        warnings.append("benchmark has no token-F1 measurements")

    by_task = {}
    for task, items in sorted(task_rows.items()):
        task_f1 = [
            _finite_number(item["token_f1"], "task token_f1")
            for item in items
            if "token_f1" in item
        ]
        by_task[task] = {
            "examples": len(items),
            "exact_match_accuracy": sum(
                bool(item.get("exact_match", False)) for item in items
            ) / len(items),
            "mean_token_f1": sum(task_f1) / len(task_f1) if task_f1 else None,
        }

    return {
        "format": "simba-intelligence-diagnostics",
        "version": 1,
        "examples": count,
        "exact_match_accuracy": exact_matches / count,
        "mean_token_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "empty_outputs": empty,
        "empty_output_fraction": empty_fraction,
        "replacement_characters": replacement,
        "repeated_tokens": repeated,
        "generated_tokens": total_tokens,
        "repetition_ratio": repetition_ratio,
        "mean_generated_characters": total_characters / count,
        "by_task": by_task,
        "thresholds": {
            "max_empty_fraction": max_empty_fraction,
            "max_repetition_ratio": max_repetition_ratio,
        },
        "warnings": warnings,
        "passed": not warnings,
        "interpretation": (
            "Diagnostic pass means only that configured output-pathology checks passed; "
            "it does not establish factuality, broad capability, or safety."
        ),
    }


def compare_benchmark_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    metric: str = "mean_token_f1",
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compare two reports on one shared metric without hiding missing evidence."""
    if metric not in {"mean_token_f1", "exact_match_accuracy"}:
        raise ValueError("metric must be mean_token_f1 or exact_match_accuracy")
    before = _finite_number(baseline.get(metric), f"baseline.{metric}")
    after = _finite_number(candidate.get(metric), f"candidate.{metric}")
    delta = after - before
    return {
        "format": "simba-benchmark-comparison",
        "version": 1,
        "metric": metric,
        "baseline": before,
        "candidate": after,
        "absolute_change": delta,
        "improved": delta > 0 if higher_is_better else delta < 0,
        "higher_is_better": higher_is_better,
    }


def write_diagnostics_report(report: dict[str, Any], path: str | Path) -> Path:
    """Atomically write a strict JSON diagnostics report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return destination

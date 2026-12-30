"""Task-sliced evaluation summaries for supplied, pre-scored examples."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def summarize_capabilities(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(rows, list):
        raise TypeError("rows must be a list")
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("each row must be an object")
        task, score = row.get("task"), row.get("score")
        if not isinstance(task, str):
            raise TypeError("task label must be text")
        if not task.strip():
            raise ValueError("task label must not be empty")
        if type(score) not in (int, float) or not 0.0 <= float(score) <= 1.0:
            raise ValueError("score must be between 0 and 1")
        groups[task].append(float(score))
    slices = {name: {"count": len(values), "mean_score": sum(values) / len(values)}
              for name, values in sorted(groups.items())}
    scores = [score for values in groups.values() for score in values]
    return {"example_count": len(scores), "mean_score": sum(scores) / len(scores) if scores else None,
            "tasks": slices, "claim_limit": "scores describe only the supplied examples"}

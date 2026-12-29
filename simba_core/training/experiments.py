"""Append-only experiment ledger with validation-only model selection."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def record_experiment(
    path: str | Path,
    *,
    name: str,
    config: dict[str, Any],
    validation_report: dict[str, Any],
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Append one experiment; refuse test/benchmark metrics for tuning decisions."""
    if not name.strip():
        raise ValueError("experiment name must not be empty")
    if validation_report.get("split") not in (None, "validation"):
        raise ValueError("experiment selection records must use validation metrics only")
    loss = validation_report.get("loss", validation_report.get("validation_loss"))
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
        raise ValueError("validation report must contain a finite non-negative loss")
    record = {
        "format": "simba-experiment",
        "version": 1,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "validation_loss": float(loss),
        "validation_perplexity": validation_report.get("perplexity", validation_report.get("validation_perplexity")),
        "checkpoint": checkpoint,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    return record


def best_experiment(path: str | Path) -> dict[str, Any]:
    """Return the lowest validation-loss record; test data is never used for selection."""
    records = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid experiment JSON: {exc.msg}") from exc
        if record.get("format") != "simba-experiment" or record.get("version") != 1:
            raise ValueError(f"line {line_number}: unsupported experiment record")
        loss = record.get("validation_loss")
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise ValueError(f"line {line_number}: invalid validation loss")
        records.append(record)
    if not records:
        raise ValueError("experiment ledger is empty")
    return min(records, key=lambda item: item["validation_loss"])

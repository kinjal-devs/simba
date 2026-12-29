"""Append-only local diagnostic history and recurrence summaries."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def record_report(report: dict[str, Any], history_path: str | Path) -> dict[str, Any]:
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            records = loaded if isinstance(loaded, list) else []
        except (OSError, json.JSONDecodeError):
            records = []
    records.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "project": report.get("project"),
        "finding_codes": [item["code"] for item in report.get("findings", [])],
    })
    path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    counts = Counter(code for entry in records for code in entry.get("finding_codes", []))
    return {
        "runs": len(records),
        "recurring": {code: count for code, count in counts.items() if count > 1},
    }

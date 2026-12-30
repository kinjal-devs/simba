"""Curate small English story corpora (including TinyStories) for SIMBA.

This module only reads local files. It deliberately does not download datasets or
assume a dataset's license. Review the source dataset license before training.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorpusReport:
    files_read: int
    records_seen: int
    records_kept: int
    duplicates_removed: int
    too_short: int
    too_long: int
    low_letter_ratio: int
    invalid_text: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _record_text(value: object, location: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        # TinyStories commonly uses "text"; some story corpora use "story".
        for key in ("text", "story"):
            candidate = value.get(key)
            if isinstance(candidate, str):
                return candidate
    raise ValueError(f"{location}: expected text/story string")


def _read_records(path: Path) -> list[tuple[str, str]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON at line {exc.lineno}") from exc
        values = value if isinstance(value, list) else [value]
        return [(f"{path.name}:{i}", _record_text(item, f"{path.name}:{i}"))
                for i, item in enumerate(values, 1)]
    if path.suffix.lower() == ".jsonl":
        records = []
        for number, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{number}: invalid JSON") from exc
            records.append((f"{path.name}:{number}", _record_text(value, f"{path.name}:{number}")))
        return records
    raise ValueError(f"unsupported input type: {path.suffix}")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def _letter_ratio(text: str) -> float:
    visible = [char for char in text if not char.isspace()]
    if not visible:
        return 0.0
    return sum(char.isalpha() for char in visible) / len(visible)


def prepare_story_corpus(
    inputs: Iterable[str | Path],
    output: str | Path,
    *,
    min_chars: int = 40,
    max_chars: int = 12_000,
    min_letter_ratio: float = 0.35,
) -> CorpusReport:
    """Normalize, lightly filter, deduplicate and write story text as JSONL."""
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 1:
        raise ValueError("min_chars must be a positive integer")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < min_chars:
        raise ValueError("max_chars must be an integer >= min_chars")
    if not math.isfinite(min_letter_ratio) or not 0.0 <= min_letter_ratio <= 1.0:
        raise ValueError("min_letter_ratio must be between 0 and 1")

    files: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            files.update(item for item in path.rglob("*")
                         if item.is_file() and item.suffix.lower() in {".json", ".jsonl"})
        elif path.is_file():
            files.add(path)
        else:
            raise FileNotFoundError(path)

    counts: Counter[str] = Counter()
    seen: set[str] = set()
    kept: list[str] = []
    for path in sorted(files, key=lambda item: item.as_posix()):
        for _, raw_text in _read_records(path):
            counts["records_seen"] += 1
            try:
                text = _normalize(raw_text)
                if any((ord(char) < 32 and char not in "\n\t") for char in text):
                    counts["invalid_text"] += 1
                    continue
                if len(text) < min_chars:
                    counts["too_short"] += 1
                    continue
                if len(text) > max_chars:
                    counts["too_long"] += 1
                    continue
                if _letter_ratio(text) < min_letter_ratio:
                    counts["low_letter_ratio"] += 1
                    continue
            except (TypeError, UnicodeError):
                counts["invalid_text"] += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                counts["duplicates_removed"] += 1
                continue
            seen.add(digest)
            kept.append(text)
            counts["records_kept"] += 1

    if not kept:
        raise ValueError("no usable stories remain after filtering; inspect source and thresholds")

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for text in kept:
            stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    temporary.replace(destination)

    return CorpusReport(
        files_read=len(files),
        records_seen=counts["records_seen"],
        records_kept=counts["records_kept"],
        duplicates_removed=counts["duplicates_removed"],
        too_short=counts["too_short"],
        too_long=counts["too_long"],
        low_letter_ratio=counts["low_letter_ratio"],
        invalid_text=counts["invalid_text"],
    )

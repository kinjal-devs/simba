"""Deterministic corpus hygiene checks and conservative filtering for M8."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from simba_core.training.corpus import Document


@dataclass(frozen=True)
class CorpusFilterResult:
    """Accepted documents and a reason-counted record of rejected inputs."""

    accepted: tuple[Document, ...]
    rejected: tuple[dict[str, str], ...]
    report: dict[str, int | float]


def filter_documents(
    documents: Sequence[Document],
    *,
    min_characters: int = 40,
    max_characters: int = 200_000,
    reject_replacement_characters: bool = True,
    reject_control_characters: bool = True,
) -> CorpusFilterResult:
    """Filter malformed or unsuitable records without silently rewriting content.

    This is a deterministic hygiene filter, not a privacy or copyright detector.
    It preserves accepted document text and source metadata exactly.
    """
    if isinstance(min_characters, bool) or not isinstance(min_characters, int) or min_characters < 1:
        raise ValueError("min_characters must be a positive integer")
    if isinstance(max_characters, bool) or not isinstance(max_characters, int) or max_characters < min_characters:
        raise ValueError("max_characters must be an integer >= min_characters")

    accepted: list[Document] = []
    rejected: list[dict[str, str]] = []
    counts: dict[str, int] = {
        "too_short": 0,
        "too_long": 0,
        "replacement_character": 0,
        "control_character": 0,
    }
    for document in documents:
        text = document.text
        reason = None
        if len(text) < min_characters:
            reason = "too_short"
        elif len(text) > max_characters:
            reason = "too_long"
        elif reject_replacement_characters and "\ufffd" in text:
            reason = "replacement_character"
        elif reject_control_characters and any(
            ord(char) < 32 and char not in "\n\r\t" for char in text
        ):
            reason = "control_character"
        if reason is None:
            accepted.append(document)
        else:
            counts[reason] += 1
            rejected.append({"source": document.source, "reason": reason})

    total = len(documents)
    report: dict[str, int | float] = {
        "input_documents": total,
        "accepted_documents": len(accepted),
        "rejected_documents": len(rejected),
        "rejection_rate": len(rejected) / total if total else 0.0,
        **counts,
    }
    return CorpusFilterResult(tuple(accepted), tuple(rejected), report)

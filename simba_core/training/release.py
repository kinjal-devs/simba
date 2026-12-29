"""Reproducible release-candidate packaging for a trained SIMBA artifact."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from simba_core.tokenizer import Tokenizer
from simba_core.training.quality import sha256_file


def create_release_bundle(
    model_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
    *,
    evaluation_report: str | Path | None = None,
    model_card_path: str | Path | None = None,
) -> Path:
    """Package model, tokenizer, evidence and a checksum manifest without network access."""
    model = Path(model_path)
    tokenizer_file = Path(tokenizer_path)
    if not model.is_file() or model.read_bytes()[:8] != b"SIMBA01\0":
        raise ValueError("model must be an existing SIMBA v1 binary artifact")
    tokenizer = Tokenizer.load(tokenizer_file)
    report_path = Path(evaluation_report) if evaluation_report else None
    if report_path is not None and not report_path.is_file():
        raise FileNotFoundError(report_path)
    card_path = Path(model_card_path) if model_card_path else None
    if card_path is not None and not card_path.is_file():
        raise FileNotFoundError(card_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    entries: dict[str, bytes] = {
        "model.simba": model.read_bytes(),
        "tokenizer.json": tokenizer_file.read_bytes(),
    }
    if report_path:
        entries["evaluation.json"] = report_path.read_bytes()
    if card_path:
        entries["MODEL_CARD.md"] = card_path.read_bytes()
    else:
        entries["MODEL_CARD.md"] = (
            "# SIMBA model card\n\n"
            "This is a locally trained SIMBA reference model. Review evaluation.json, "
            "dataset provenance and training configuration before use. Small-corpus "
            "training is not evidence of general-purpose language competence. "
            "No safety or factuality guarantee is implied.\n"
        ).encode("utf-8")
    manifest: dict[str, Any] = {
        "format": "simba-release",
        "version": 1,
        "model_sha256": hashlib.sha256(entries["model.simba"]).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(entries["tokenizer.json"]).hexdigest(),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(entries.items())},
        "evaluation_included": report_path is not None,
        "model_card_included": True,
    }
    entries["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(entries.items()):
                archive.writestr(name, data)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination

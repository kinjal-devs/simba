"""Local .simba model inventory with SHA-256 integrity verification."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "models.json"
        if not self.manifest.exists():
            self._write({})

    def _read(self) -> dict[str, Any]:
        try:
            value = json.loads(self.manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("model registry manifest is unreadable") from exc
        if not isinstance(value, dict):
            raise ValueError("model registry manifest must be an object")
        return value

    def _write(self, value: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.root, delete=False) as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\\n")
            temp = Path(handle.name)
        temp.replace(self.manifest)

    def register(self, model_id: str, path: str | Path) -> dict[str, Any]:
        if not isinstance(model_id, str):
            raise TypeError("model id must be text")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", model_id):
            raise ValueError("invalid model id")
        model_path = Path(path).expanduser().resolve()
        try:
            relative = model_path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("model must be inside the registry root") from exc
        if not model_path.is_file() or model_path.suffix != ".simba":
            raise ValueError("model must be an existing .simba file")
        digest = hashlib.sha256()
        with model_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        entry = {"path": relative.as_posix(), "sha256": digest.hexdigest(), "size_bytes": model_path.stat().st_size}
        records = self._read()
        records[model_id] = entry
        self._write(records)
        return entry

    def list_models(self) -> dict[str, Any]:
        return self._read()

    def verify(self, model_id: str) -> dict[str, Any]:
        entry = self._read().get(model_id)
        if not isinstance(entry, dict):
            return {"ok": False, "error": "unknown_model"}
        path = (self.root / str(entry.get("path", ""))).resolve()
        try:
            path.relative_to(self.root)
        except ValueError:
            return {"ok": False, "error": "path_outside_registry"}
        if not path.is_file():
            return {"ok": False, "error": "model_missing"}
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != entry.get("sha256"):
            return {"ok": False, "error": "hash_mismatch"}
        return {"ok": True, "model_id": model_id, "sha256": actual, "size_bytes": path.stat().st_size}

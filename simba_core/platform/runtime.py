"""Small composition root for SIMBA's local platform services."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from simba_core.platform.diagnostics import diagnose
from simba_core.platform.memory import MemoryStore
from simba_core.platform.models import ModelRegistry


class PlatformRuntime:
    def __init__(self, data_dir: str | Path, namespace: str = "default") -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.memory = MemoryStore(self.data_dir / "memory.sqlite3", namespace)
        self.models = ModelRegistry(self.data_dir / "models")

    def health(self, native_library: str | Path | None = None) -> dict[str, Any]:
        return diagnose(self.data_dir, self.models, native_library)

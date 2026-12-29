"""Read-only local platform checks; no network probes or source mutation."""
from __future__ import annotations

import platform
import shutil
from pathlib import Path
from typing import Any

from simba_core.platform.models import ModelRegistry


def diagnose(data_dir: str | Path, registry: ModelRegistry, native_library: str | Path | None = None) -> dict[str, Any]:
    root = Path(data_dir).expanduser().resolve()
    models = registry.list_models()
    model_checks = {name: registry.verify(name) for name in sorted(models)}
    library_ok = bool(native_library and Path(native_library).expanduser().is_file())
    disk = shutil.disk_usage(root if root.exists() else root.parent)
    return {
        "status": "ok" if all(v.get("ok") for v in model_checks.values()) else "degraded",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "data_directory_exists": root.exists(),
        "free_disk_bytes": disk.free,
        "registered_models": model_checks,
        "native_library_available": library_ok,
        "network_access_required": False,
        "checks_are_read_only": True,
    }

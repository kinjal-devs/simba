"""Read-only local platform checks; no network probes or source mutation."""
from __future__ import annotations

import platform
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from simba_core.platform.models import ModelRegistry


def _check_sqlite(path: Path) -> dict[str, Any]:
    """Check an existing SQLite database without creating or modifying it."""
    if not path.is_file():
        return {"ok": False, "error": "database_missing"}
    try:
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
    except sqlite3.Error:
        return {"ok": False, "error": "database_unreadable"}
    return {"ok": True}


def diagnose(
    data_dir: str | Path,
    registry: ModelRegistry,
    native_library: str | Path | None = None,
) -> dict[str, Any]:
    """Return evidence-based local readiness checks without writing to disk."""
    root = Path(data_dir).expanduser().resolve()
    database_checks = {
        "memory": _check_sqlite(root / "memory.sqlite3"),
        "knowledge": _check_sqlite(root / "knowledge.sqlite3"),
    }
    try:
        models = registry.list_models()
        model_checks = {name: registry.verify(name) for name in sorted(models)}
        registry_check = {"ok": True}
    except (OSError, TypeError, ValueError):
        model_checks = {}
        registry_check = {"ok": False, "error": "registry_unreadable"}
    native_check = (
        {"status": "not_configured"}
        if native_library is None
        else {
            "status": "available"
            if Path(native_library).expanduser().is_file()
            else "missing"
        }
    )
    disk_root = root if root.exists() else next(
        (parent for parent in root.parents if parent.exists()), Path.cwd()
    )
    disk = shutil.disk_usage(disk_root)
    checks_ok = (
        root.is_dir()
        and all(check.get("ok", False) for check in database_checks.values())
        and registry_check["ok"]
        and all(check.get("ok", False) for check in model_checks.values())
        and native_check["status"] != "missing"
    )
    return {
        "status": "ok" if checks_ok else "degraded",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "data_directory_exists": root.is_dir(),
        "free_disk_bytes": disk.free,
        "sqlite_databases": database_checks,
        "model_registry": registry_check,
        "registered_models": model_checks,
        "native_library": native_check,
        "native_library_available": native_check["status"] == "available",
        "network_access_required": False,
        "checks_are_read_only": True,
    }

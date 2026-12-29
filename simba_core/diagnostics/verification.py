"""Run tests in a disposable workspace copy.

This is workspace isolation, not a security sandbox: subprocesses retain the
current user's OS permissions and may access the network. Use only trusted code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def verify_in_temporary_workspace(
    root: str | Path, *, timeout_seconds: int = 300
) -> dict[str, Any]:
    """Copy source/tests/config into a temp directory and run pytest there."""
    base = Path(root).resolve()
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    with tempfile.TemporaryDirectory(prefix="simba-verify-") as temporary:
        workspace = Path(temporary) / "project"
        workspace.mkdir()
        for name in ("simba_core", "tests", "pyproject.toml", "setup.cfg", "pytest.ini"):
            source = base / name
            if source.is_dir():
                shutil.copytree(
                    source, workspace / name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                )
            elif source.is_file():
                shutil.copy2(source, workspace / name)
        if not (workspace / "tests").exists():
            return {"status": "not_run", "reason": "No tests/ directory found."}
        env = os.environ.copy()
        env["PYTHONPATH"] = str(workspace) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=workspace, env=env, capture_output=True, text=True,
                timeout=timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout", "timeout_seconds": timeout_seconds,
                "stdout": exc.stdout or "", "stderr": exc.stderr or "",
            }
        return {
            "status": "passed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "stdout": completed.stdout[-12000:],
            "stderr": completed.stderr[-12000:],
            "workspace_discarded": True,
        }

"""Run tests in a disposable workspace copy and extract actionable failures.

This is workspace isolation, not a security sandbox. Test subprocesses retain the
current user's OS permissions and may access the network. Use only trusted code.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import typing


_FAILURE_HEADER = re.compile(r"^_{3,} (.+?) _{3,}$", re.MULTILINE)
_TRACE_FRAME = re.compile(r"^>\s+(.+?\.py):(\d+)(?:\s+in\s+(.+))?$", re.MULTILINE)
_ERROR_LINE = re.compile(r"^E\s+([A-Za-z_][\w.]*(?:Error|Exception|Failure|Warning)):\s*(.*)$", re.MULTILINE)


def _extract_failures(output: str, workspace: Path) -> list[dict[str, typing.Any]]:
    """Extract test id, last project frame and observed exception from pytest output."""
    marker = " FAILURES "
    if marker not in output:
        return []
    section = output.split(marker, 1)[1].split(" short test summary info ", 1)[0]
    failures: list[dict[str, typing.Any]] = []
    starts = list(_FAILURE_HEADER.finditer(section))
    for index, match in enumerate(starts):
        block_end = starts[index + 1].start() if index + 1 < len(starts) else len(section)
        block = section[match.end():block_end]
        frames = list(_TRACE_FRAME.finditer(block))
        frame = frames[-1] if frames else None
        error_lines = list(_ERROR_LINE.finditer(block))
        error = error_lines[-1] if error_lines else None
        location = None
        if frame:
            frame_path = Path(frame.group(1))
            try:
                location = frame_path.resolve().relative_to(workspace.resolve()).as_posix()
            except (OSError, ValueError):
                location = frame.group(1)
        failures.append({
            "test": match.group(1).strip(),
            "file": location,
            "line": int(frame.group(2)) if frame else None,
            "function": frame.group(3).strip() if frame and frame.group(3) else None,
            "exception": error.group(1) if error else None,
            "message": error.group(2).strip() if error else None,
            "evidence": "Extracted from pytest's failure traceback; inspect the full output for surrounding context.",
            "root_cause_status": "evidence_captured_needs_review",
        })
    return failures


def verify_in_temporary_workspace(
    root: str | Path, *, timeout_seconds: int = 300
) -> dict[str, typing.Any]:
    """Copy source/tests/config to temp and run pytest; return structured failure locations."""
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
                [sys.executable, "-m", "pytest", "-q", "--tb=long"],
                cwd=workspace, env=env, capture_output=True, text=True,
                timeout=timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout", "timeout_seconds": timeout_seconds,
                "stdout": exc.stdout or "", "stderr": exc.stderr or "",
                "failures": [],
            }
        combined = completed.stdout + "\n" + completed.stderr
        return {
            "status": "passed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "stdout": completed.stdout[-12000:],
            "stderr": completed.stderr[-12000:],
            "failures": _extract_failures(combined, workspace),
            "workspace_discarded": True,
        }

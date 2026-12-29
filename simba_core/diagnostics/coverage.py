"""Measure line and branch coverage in a disposable SIMBA workspace.

This executes the project's tests. The temporary workspace prevents ordinary test
artifacts from changing the checkout, but it is not a security sandbox.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def measure_coverage_in_temporary_workspace(
    root: str | Path, *, timeout_seconds: int = 300
) -> dict[str, Any]:
    """Run pytest under coverage.py and return line/branch details for simba_core."""
    base = Path(root).resolve()
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    with tempfile.TemporaryDirectory(prefix="simba-coverage-") as temporary:
        workspace = Path(temporary) / "project"
        workspace.mkdir()
        for name in ("simba_core", "tests", "pyproject.toml", "setup.cfg", "pytest.ini"):
            source = base / name
            if source.is_dir():
                shutil.copytree(
                    source,
                    workspace / name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                )
            elif source.is_file():
                shutil.copy2(source, workspace / name)

        if not (workspace / "tests").exists():
            return {"status": "not_run", "reason": "No tests/ directory found."}

        env = os.environ.copy()
        env["PYTHONPATH"] = str(workspace) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        data_file = workspace / ".coverage"
        json_file = workspace / "coverage.json"
        run_command = [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--branch",
            "--source=simba_core",
            f"--data-file={data_file}",
            "-m",
            "pytest",
            "-q",
        ]
        try:
            test_run = subprocess.run(
                run_command,
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except FileNotFoundError:
            return {
                "status": "unavailable",
                "reason": "coverage.py is not installed in the active Python environment.",
                "install_hint": 'Install SIMBA development dependencies with: python -m pip install -e ".[dev]"',
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "timeout_seconds": timeout_seconds,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
                "workspace_discarded": True,
            }

        if test_run.returncode != 0:
            if "No module named coverage" in test_run.stderr:
                return {
                    "status": "unavailable",
                    "reason": "coverage.py is not installed in the active Python environment.",
                    "install_hint": 'Install SIMBA development dependencies with: python -m pip install -e ".[dev]"',
                }
            return {
                "status": "tests_failed",
                "returncode": test_run.returncode,
                "stdout": test_run.stdout[-12000:],
                "stderr": test_run.stderr[-12000:],
                "workspace_discarded": True,
            }

        json_command = [
            sys.executable,
            "-m",
            "coverage",
            "json",
            f"--data-file={data_file}",
            "-o",
            str(json_file),
            "--pretty-print",
        ]
        try:
            report_run = subprocess.run(
                json_command,
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "timeout_seconds": timeout_seconds,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
                "workspace_discarded": True,
            }

        if report_run.returncode != 0 or not json_file.is_file():
            return {
                "status": "failed",
                "returncode": report_run.returncode,
                "stdout": report_run.stdout[-12000:],
                "stderr": report_run.stderr[-12000:],
                "workspace_discarded": True,
            }

        try:
            raw = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "status": "failed",
                "reason": f"Could not read coverage JSON: {exc}",
                "workspace_discarded": True,
            }

        files: list[dict[str, Any]] = []
        for filename, details in sorted(raw.get("files", {}).items()):
            summary = details.get("summary", {})
            files.append(
                {
                    "file": Path(filename).as_posix(),
                    "lines_covered": summary.get("covered_lines", 0),
                    "lines_missing": summary.get("missing_lines", 0),
                    "line_percent": summary.get("percent_covered", 0.0),
                    "missing_line_numbers": details.get("missing_lines", []),
                    "branches_covered": summary.get("covered_branches", 0),
                    "branches_missing": summary.get("missing_branches", 0),
                    "branch_percent": summary.get("percent_covered_branches", 0.0),
                    "missing_branches": details.get("missing_branches", []),
                }
            )

        totals = raw.get("totals", {})
        return {
            "schema_version": 1,
            "status": "passed",
            "mode": "dynamic_line_and_branch_coverage",
            "scope": "simba_core",
            "tests": {
                "status": "passed",
                "stdout": test_run.stdout[-12000:],
                "stderr": test_run.stderr[-12000:],
            },
            "summary": {
                "files_measured": len(files),
                "lines_covered": totals.get("covered_lines", 0),
                "lines_missing": totals.get("missing_lines", 0),
                "line_percent": totals.get("percent_covered", 0.0),
                "branches_covered": totals.get("covered_branches", 0),
                "branches_missing": totals.get("missing_branches", 0),
                "branch_percent": totals.get("percent_covered_branches", 0.0),
            },
            "files": files,
            "limitations": [
                "Coverage measures execution, not correctness or assertion quality.",
                "Only code executed by this test run is measured.",
                "Branch coverage depends on branches recognized by coverage.py.",
                "The temporary workspace is not a security sandbox; tests retain current-user permissions and network access.",
            ],
            "workspace_discarded": True,
        }

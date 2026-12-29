"""Rule-based, read-only project inspection. No source files are modified."""

from __future__ import annotations

import ast
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    category: str
    title: str
    evidence: str
    recommendation: str


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def inspect_project(root: str | Path) -> dict[str, Any]:
    """Inspect repository structure, Python syntax, dependencies and test presence."""
    base = Path(root).resolve()
    findings: list[Finding] = []
    py_files = sorted(
        path for path in base.rglob("*.py")
        if not any(part in {".git", ".venv", "venv", "__pycache__"} for part in path.parts)
    )
    test_files = [path for path in py_files if "tests" in path.parts or path.name.startswith("test_")]
    source_files = [path for path in py_files if path not in test_files]

    for path in source_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as exc:
            findings.append(Finding(
                "PY-SYNTAX", "error", "code", "Python syntax error",
                f"{path.relative_to(base)}: {exc}",
                "Fix the syntax error, then rerun isolated verification.",
            ))

    config = _read_toml(base / "pyproject.toml")
    project = config.get("project", {})
    dependencies = list(project.get("dependencies", []))
    optional = project.get("optional-dependencies", {})
    optional_dependencies = {
        group: list(items) for group, items in optional.items()
    } if isinstance(optional, dict) else {}
    names = Counter(
        item.split(";")[0].split("[")[0].split(">")[0].split("=")[0].strip().lower()
        for item in dependencies
    )
    for name, count in names.items():
        if count > 1:
            findings.append(Finding(
                "DEP-DUPLICATE", "warning", "dependency", "Duplicate dependency declaration",
                f"{name} appears {count} times in project.dependencies.",
                "Consolidate duplicate dependency declarations.",
            ))

    if not test_files:
        findings.append(Finding(
            "TEST-NONE", "error", "tests", "No Python test files found",
            "No test_*.py files or tests/ Python modules were discovered.",
            "Add tests for public behavior and failure paths.",
        ))
    if not (base / ".github" / "workflows").exists():
        findings.append(Finding(
            "CI-MISSING", "warning", "architecture", "No CI workflow directory",
            ".github/workflows was not found.",
            "Add repeatable CI checks for supported Python versions and native builds.",
        ))
    docs = list((base / "docs").rglob("*.md")) if (base / "docs").exists() else []
    if not docs:
        findings.append(Finding(
            "DOCS-MISSING", "warning", "architecture", "No architecture documentation",
            "No Markdown files were found under docs/.",
            "Document component boundaries, formats, invariants and recovery procedures.",
        ))

    findings.extend([
        Finding(
            "QUALITY-NOT-MEASURED", "info", "reasoning_quality",
            "Reasoning quality is not measured by static inspection",
            "No trusted task benchmark or human-reviewed evaluation dataset is inferred automatically.",
            "Add a versioned evaluation set with expected answers, scoring rules and regression thresholds.",
        ),
        Finding(
            "PERF-NOT-MEASURED", "info", "performance",
            "Runtime performance has not been benchmarked",
            "Static inspection does not establish latency, memory use or throughput.",
            "Run repeatable workload benchmarks and record hardware, configuration and measurements.",
        ),
    ])
    counts = Counter(item.severity for item in findings)
    return {
        "schema_version": 1,
        "project": str(base),
        "summary": {
            "python_files": len(py_files),
            "source_files": len(source_files),
            "test_files": len(test_files),
            "dependencies": dependencies,
            "optional_dependencies": optional_dependencies,
            "findings": dict(counts),
        },
        "findings": [asdict(item) for item in findings],
    }


def write_report(report: dict[str, Any], destination: str | Path) -> Path:
    """Write a JSON report to the caller-selected destination."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    return path

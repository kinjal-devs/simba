"""Read-only code inspection with exact source locations and evidence."""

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
    file: str | None = None
    line: int | None = None
    column: int | None = None
    source_line: str | None = None
    confidence: str = "high"


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _source_line(path: Path, line: int | None) -> str | None:
    if line is None:
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return lines[line - 1].strip() if 0 < line <= len(lines) else None
    except (OSError, UnicodeError):
        return None


def _is_local_module(base: Path, module: str, local_roots: set[str]) -> bool:
    parts = module.split(".")
    if not parts or parts[0] not in local_roots:
        return True
    target = base.joinpath(*parts)
    return target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()


def _missing_local_imports(
    path: Path, base: Path, tree: ast.AST, local_roots: set[str]
) -> list[Finding]:
    findings: list[Finding] = []
    relative_path = path.relative_to(base)
    relative = relative_path.as_posix()
    package_parts = list(relative_path.parent.parts)
    if not (path.parent / "__init__.py").exists():
        package_parts = []

    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                keep = max(0, len(package_parts) - node.level + 1)
                prefix = package_parts[:keep]
                if node.module:
                    prefix.extend(node.module.split("."))
                module = ".".join(prefix)
            else:
                module = node.module or ""
            if module:
                modules.append(module)

        for module in modules:
            if not _is_local_module(base, module, local_roots):
                findings.append(Finding(
                    "IMPORT-LOCAL-MISSING", "error", "code",
                    "Import points to a missing local module",
                    f"Import '{module}' at {relative}:{node.lineno} cannot be resolved inside this repository.",
                    "Check the module name, file path, package __init__.py files and spelling.",
                    str(relative), node.lineno, node.col_offset + 1,
                    _source_line(path, node.lineno),
                ))
    return findings


def inspect_project(root: str | Path) -> dict[str, Any]:
    """Inspect Python syntax, local imports, dependencies and project structure."""
    base = Path(root).resolve()
    findings: list[Finding] = []
    excluded = {".git", ".venv", "venv", "__pycache__", ".tox", "build", "dist"}
    py_files = sorted(
        path for path in base.rglob("*.py")
        if not any(part in excluded for part in path.relative_to(base).parts)
    )
    test_files = [
        path for path in py_files
        if "tests" in path.relative_to(base).parts or path.name.startswith("test_")
    ]
    source_files = [path for path in py_files if path not in test_files]
    local_roots = {
        path.stem for path in base.glob("*.py")
    } | {
        path.name for path in base.iterdir()
        if path.is_dir() and (path / "__init__.py").exists()
    }

    for path in py_files:
        relative = path.relative_to(base).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        except SyntaxError as exc:
            findings.append(Finding(
                "PY-SYNTAX", "error", "code", "Python syntax error",
                f"{exc.msg} at {relative}:{exc.lineno}:{exc.offset or 1}.",
                "Correct this exact line, then rerun the diagnostic and tests.",
                relative, exc.lineno, exc.offset, (exc.text or "").strip(),
            ))
        except (OSError, UnicodeError) as exc:
            findings.append(Finding(
                "PY-READ", "error", "code", "Python file could not be read",
                f"{relative}: {type(exc).__name__}: {exc}",
                "Check file encoding and filesystem permissions.", relative,
            ))
        else:
            findings.extend(_missing_local_imports(path, base, tree, local_roots))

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
            "No trusted task benchmark or human-reviewed evaluation dataset is configured.",
            "Add versioned evaluation tasks, scoring rules and regression thresholds.",
            confidence="high",
        ),
        Finding(
            "PERF-NOT-MEASURED", "info", "performance",
            "Runtime performance has not been benchmarked",
            "Static inspection does not establish latency, memory use or throughput.",
            "Run repeatable workload benchmarks and record hardware and measurements.",
            confidence="high",
        ),
    ])
    counts = Counter(item.severity for item in findings)
    return {
        "schema_version": 2,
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
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path

"""Heuristic, read-only test-gap analysis based on Python AST structure."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any


_EXCLUDED = {".git", ".venv", "venv", "__pycache__", ".tox", "build", "dist"}


def _python_files(root: Path) -> tuple[list[Path], list[Path]]:
    files = sorted(
        path for path in root.rglob("*.py")
        if not any(part in _EXCLUDED for part in path.relative_to(root).parts)
    )
    tests = [
        path for path in files
        if "tests" in path.relative_to(root).parts or path.name.startswith("test_")
    ]
    sources = [path for path in files if path not in tests]
    return sources, tests


def _module_name(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _test_imports(path: Path, known_modules: set[str]) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return set()
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
            for alias in node.names:
                candidate = f"{node.module}.{alias.name}"
                if candidate in known_modules:
                    imports.add(candidate)
    return imports


def _test_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return set()
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    }


def _public_callables(path: Path) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return []
    items: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            items.append({"name": node.name, "line": node.lineno, "kind": "function"})
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for member in node.body:
                if (
                    isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not member.name.startswith("_")
                    and member.name not in {"__init__", "__repr__", "__str__"}
                ):
                    items.append({
                        "name": f"{node.name}.{member.name}",
                        "line": member.lineno,
                        "kind": "method",
                    })
    return items


def analyze_test_gaps(root: str | Path) -> dict[str, Any]:
    """Report heuristic test gaps; never execute or modify project code."""
    base = Path(root).resolve()
    sources, tests = _python_files(base)
    known_modules = {_module_name(path, base) for path in sources}
    test_data = [
        (path, _test_imports(path, known_modules), _test_names(path))
        for path in tests
    ]
    gaps: list[dict[str, Any]] = []
    modules_analyzed = 0

    for source in sources:
        relative = source.relative_to(base)
        if relative.name == "__init__.py":
            continue
        module = _module_name(source, base)
        if not module:
            continue
        modules_analyzed += 1
        try:
            ast.parse(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError):
            continue
        stem = source.stem
        related = [
            (path, names)
            for path, imports, names in test_data
            if module in imports
            or any(item.startswith(module + ".") for item in imports)
            or path.stem in {f"test_{stem}", f"{stem}_test"}
        ]
        if not related:
            gaps.append({
                "code": "TEST-MODULE-UNLINKED",
                "severity": "warning",
                "file": relative.as_posix(),
                "line": None,
                "subject": module,
                "evidence": "No test file was found that imports this module or matches its filename.",
                "recommendation": f"Add tests that import {module} and exercise its public behavior.",
                "confidence": "low",
            })
            continue

        names = set().union(*(test_names for _, test_names in related))
        for callable_info in _public_callables(source):
            callable_name = callable_info["name"].split(".")[-1]
            expected_test_name = f"test_{callable_name}"
            if expected_test_name not in names:
                gaps.append({
                    "code": "TEST-CALLABLE-NOT-NAMED",
                    "severity": "info",
                    "file": relative.as_posix(),
                    "line": callable_info["line"],
                    "subject": callable_info["name"],
                    "evidence": (
                        f"No directly named {expected_test_name} test was found in "
                        f"{len(related)} related test file(s). Indirect coverage may exist."
                    ),
                    "recommendation": (
                        f"Review whether {callable_info['name']} needs a dedicated test "
                        "for normal behavior and relevant edge cases."
                    ),
                    "confidence": "low",
                })

    return {
        "schema_version": 1,
        "mode": "read_only_heuristic",
        "summary": {
            "source_modules_analyzed": modules_analyzed,
            "test_files_analyzed": len(tests),
            "candidate_gaps": len(gaps),
        },
        "gaps": gaps,
        "limitations": [
            "Static name matching cannot prove that behavior is untested; indirect tests may cover it.",
            "Branch and line coverage are not measured by this analysis.",
            "Dynamic coverage requires running a coverage tool against a controlled test suite.",
            "Results are candidates for human review, not confirmed defects.",
        ],
    }

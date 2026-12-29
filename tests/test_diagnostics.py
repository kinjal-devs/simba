from __future__ import annotations

import json

from simba_core.diagnostics.history import record_report
from simba_core.diagnostics.inspector import inspect_project, write_report
from simba_core.diagnostics.verification import (
    _extract_failures,
    verify_in_temporary_workspace,
)


def test_inspector_reports_quality_and_performance_limits(tmp_path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_sample.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["sample>=1"]\n', encoding="utf-8"
    )
    report = inspect_project(tmp_path)
    codes = {finding["code"] for finding in report["findings"]}
    assert "QUALITY-NOT-MEASURED" in codes
    assert "PERF-NOT-MEASURED" in codes
    assert report["summary"]["test_files"] == 1


def test_inspector_reports_exact_syntax_error_location(tmp_path) -> None:
    source = tmp_path / "broken.py"
    source.write_text("def broken(:\n    pass\n", encoding="utf-8")
    report = inspect_project(tmp_path)
    finding = next(item for item in report["findings"] if item["code"] == "PY-SYNTAX")
    assert finding["file"] == "broken.py"
    assert finding["line"] == 1
    assert finding["column"] is not None
    assert "invalid syntax" in finding["evidence"]


def test_inspector_reports_missing_local_module(tmp_path) -> None:
    package = tmp_path / "sample_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    source = package / "app.py"
    source.write_text("from .missing_module import run\n", encoding="utf-8")
    report = inspect_project(tmp_path)
    finding = next(item for item in report["findings"] if item["code"] == "IMPORT-LOCAL-MISSING")
    assert finding["file"] == "sample_pkg/app.py"
    assert finding["line"] == 1
    assert "sample_pkg.missing_module" in finding["evidence"]


def test_verification_extracts_test_failure_location(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = (
        " FAILURES \n"
        "________________ test_broken_case ________________\n"
        f"> {workspace / 'tests' / 'test_sample.py'}:17 in test_broken_case\n"
        "E   AssertionError: expected 3, got 2\n"
    )
    failures = _extract_failures(output, workspace)
    assert failures == [{
        "test": "test_broken_case",
        "file": "tests/test_sample.py",
        "line": 17,
        "function": "test_broken_case",
        "exception": "AssertionError",
        "message": "expected 3, got 2",
        "evidence": "Extracted from pytest's failure traceback; inspect the full output for surrounding context.",
        "root_cause_status": "evidence_captured_needs_review",
    }]


def test_history_tracks_recurring_findings(tmp_path) -> None:
    report = {"project": "demo", "findings": [{"code": "EXAMPLE"}]}
    path = tmp_path / "history.json"
    record_report(report, path)
    summary = record_report(report, path)
    assert summary["runs"] == 2
    assert summary["recurring"] == {"EXAMPLE": 2}
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 2


def test_report_writer_creates_parent_directory(tmp_path) -> None:
    destination = tmp_path / "reports" / "latest.json"
    write_report({"ok": True}, destination)
    contents = destination.read_text(encoding="utf-8")
    assert contents.endswith("\n")
    assert not contents.endswith(r"\n")
    assert json.loads(contents) == {"ok": True}


def test_verifier_rejects_invalid_timeout(tmp_path) -> None:
    try:
        verify_in_temporary_workspace(tmp_path, timeout_seconds=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("expected ValueError")



def test_investigator_identifies_static_syntax_cause() -> None:
    from simba_core.diagnostics.investigator import investigate_report

    report = {
        "findings": [{
            "code": "PY-SYNTAX",
            "evidence": "invalid syntax at app.py:4",
            "file": "app.py",
            "line": 4,
            "recommendation": "Fix syntax.",
        }]
    }
    result = investigate_report(report)
    item = result["findings"][0]
    assert item["status"] == "detected_cause"
    assert item["confidence"] == "high"
    assert "app.py:4" in item["evidence"][1]
    assert result["mode"] == "read_only"


def test_investigator_does_not_overclaim_assertion_root_cause() -> None:
    from simba_core.diagnostics.investigator import investigate_report

    report = {
        "findings": [],
        "verification": {
            "failures": [{
                "test": "test_total",
                "file": "tests/test_math.py",
                "line": 9,
                "exception": "AssertionError",
                "message": "expected 4, got 3",
            }]
        },
    }
    result = investigate_report(report)
    item = result["test_failures"][0]
    assert item["status"] == "failure_mechanism_identified"
    assert "does not establish" in item["likely_cause"]
    assert item["confidence"] == "medium"


def test_investigator_correlates_recurring_history_without_mutation(tmp_path) -> None:
    from simba_core.diagnostics.investigator import investigate_report

    history = tmp_path / "history.json"
    history.write_text(
        json.dumps([
            {"finding_codes": ["PY-SYNTAX"]},
            {"finding_codes": ["PY-SYNTAX", "DEP-DUPLICATE"]},
        ]),
        encoding="utf-8",
    )
    before = history.read_text(encoding="utf-8")
    result = investigate_report(
        {"findings": [{
            "code": "PY-SYNTAX",
            "evidence": "parse failed",
            "recommendation": "Inspect syntax.",
        }]},
        history_path=history,
    )
    assert result["findings"][0]["recurrence_count"] == 2
    assert history.read_text(encoding="utf-8") == before


def test_investigator_handles_missing_or_malformed_history(tmp_path) -> None:
    from simba_core.diagnostics.investigator import investigate_report

    result = investigate_report(
        {"findings": [{"code": "CUSTOM", "evidence": "unknown", "recommendation": "Review."}]},
        history_path=tmp_path / "missing.json",
    )
    assert result["findings"][0]["status"] == "hypothesis_needs_review"
    assert result["findings"][0]["recurrence_count"] == 0


def test_test_gap_analysis_finds_unlinked_module_and_named_callable_gap(tmp_path) -> None:
    from simba_core.diagnostics.test_gaps import analyze_test_gaps

    package = tmp_path / "sample_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "maths.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b\n",
        encoding="utf-8",
    )
    (package / "unused.py").write_text(
        "def transform(value):\n    return value\n", encoding="utf-8"
    )
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_maths.py").write_text(
        "from sample_pkg import maths\n\ndef test_add():\n    assert maths.add(1, 2) == 3\n",
        encoding="utf-8",
    )

    result = analyze_test_gaps(tmp_path)
    assert result["mode"] == "read_only_heuristic"
    assert any(
        gap["code"] == "TEST-CALLABLE-NOT-NAMED" and gap["subject"] == "subtract"
        for gap in result["gaps"]
    )
    assert any(
        gap["code"] == "TEST-MODULE-UNLINKED" and gap["subject"] == "sample_pkg.unused"
        for gap in result["gaps"]
    )


def test_test_gap_analysis_handles_syntax_errors_without_execution(tmp_path) -> None:
    from simba_core.diagnostics.test_gaps import analyze_test_gaps

    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    result = analyze_test_gaps(tmp_path)
    assert result["summary"]["source_modules_analyzed"] == 1
    assert result["gaps"] == []


def test_test_gap_analysis_does_not_modify_project_files(tmp_path) -> None:
    from simba_core.diagnostics.test_gaps import analyze_test_gaps

    source = tmp_path / "module.py"
    source.write_text("def run():\n    return 1\n", encoding="utf-8")
    before = source.read_bytes()
    analyze_test_gaps(tmp_path)
    assert source.read_bytes() == before



def test_dynamic_coverage_measures_lines_and_branches_in_temporary_workspace(tmp_path) -> None:
    from simba_core.diagnostics.coverage import measure_coverage_in_temporary_workspace

    package = tmp_path / "simba_core"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "sample.py").write_text(
        "def classify(value):\n"
        "    if value > 0:\n"
        "        return 'positive'\n"
        "    return 'other'\n",
        encoding="utf-8",
    )
    test_dir = tmp_path / "tests"
    test_dir.mkdir()
    (test_dir / "test_sample.py").write_text(
        "from simba_core.sample import classify\n"
        "def test_positive():\n"
        "    assert classify(1) == 'positive'\n",
        encoding="utf-8",
    )

    result = measure_coverage_in_temporary_workspace(tmp_path)
    assert result["status"] == "passed"
    assert result["mode"] == "dynamic_line_and_branch_coverage"
    assert result["summary"]["files_measured"] == 1
    assert result["summary"]["line_percent"] < 100
    assert result["files"][0]["file"] == "simba_core/sample.py"
    assert result["files"][0]["missing_line_numbers"]
    assert result["summary"]["branches_missing"] > 0


def test_dynamic_coverage_rejects_invalid_timeout(tmp_path) -> None:
    from simba_core.diagnostics.coverage import measure_coverage_in_temporary_workspace

    try:
        measure_coverage_in_temporary_workspace(tmp_path, timeout_seconds=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("expected ValueError")

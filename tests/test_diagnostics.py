from __future__ import annotations

import json

from simba_core.diagnostics.history import record_report
from simba_core.diagnostics.inspector import inspect_project, write_report
from simba_core.diagnostics.verification import verify_in_temporary_workspace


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

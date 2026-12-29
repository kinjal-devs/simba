"""Evidence-based, read-only root-cause investigation for diagnostic reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _history_counts(history_path: str | Path | None) -> dict[str, int]:
    if history_path is None:
        return {}
    path = Path(history_path)
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(records, list):
        return {}
    counts: dict[str, int] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        codes = record.get("finding_codes", [])
        if not isinstance(codes, list):
            continue
        for code in codes:
            if isinstance(code, str):
                counts[code] = counts.get(code, 0) + 1
    return counts


def _finding_investigation(finding: dict[str, Any], recurrence: int) -> dict[str, Any]:
    code = finding.get("code", "UNKNOWN")
    evidence = [str(finding.get("evidence", ""))]
    recommendation = str(finding.get("recommendation", "Review the finding manually."))
    if finding.get("file"):
        evidence.append(
            f"Location: {finding['file']}:{finding.get('line') or '?'}"
        )

    if code == "PY-SYNTAX":
        cause = "The Python parser rejected the source at the reported location."
        status, confidence = "detected_cause", "high"
    elif code == "IMPORT-LOCAL-MISSING":
        cause = "A local import target could not be resolved within the inspected repository."
        status, confidence = "detected_cause", "high"
    elif code == "DEP-DUPLICATE":
        cause = "The same normalized dependency name is declared more than once."
        status, confidence = "detected_cause", "high"
    elif code == "TEST-NONE":
        cause = "The inspector did not discover Python test files using its configured discovery rules."
        status, confidence = "detected_condition", "high"
    else:
        cause = (
            "The finding establishes the reported condition, but the underlying cause "
            "requires additional project-specific evidence."
        )
        status, confidence = "hypothesis_needs_review", "low"

    if recurrence > 1:
        evidence.append(f"Finding code has appeared in {recurrence} recorded diagnostic runs.")
    return {
        "finding_code": code,
        "status": status,
        "confidence": confidence,
        "likely_cause": cause,
        "evidence": evidence,
        "recommended_next_step": recommendation,
        "recurrence_count": recurrence,
    }


def _failure_investigation(failure: dict[str, Any]) -> dict[str, Any]:
    exception = str(failure.get("exception") or "UnknownFailure")
    message = str(failure.get("message") or "")
    evidence = [
        f"Observed {exception}: {message}".rstrip(),
        f"Test: {failure.get('test', 'unknown')}",
    ]
    if failure.get("file"):
        evidence.append(f"Traceback location: {failure['file']}:{failure.get('line') or '?'}")

    if exception == "AssertionError":
        cause = (
            "The test's expected condition did not match the observed result. "
            "The traceback alone does not establish whether the defect is in the "
            "implementation, test expectation, or test data."
        )
        status, confidence = "failure_mechanism_identified", "medium"
        next_step = "Reproduce the test and compare the expected value, actual value, and relevant input."
    elif exception in {"ImportError", "ModuleNotFoundError"}:
        cause = "Python could not import a required module while executing the test."
        status, confidence = "failure_mechanism_identified", "medium"
        next_step = "Check the named module, package layout, active interpreter, and declared dependencies."
    elif exception in {"SyntaxError", "IndentationError"}:
        cause = "Python could not parse a module imported or executed by the test."
        status, confidence = "failure_mechanism_identified", "high"
        next_step = "Inspect the reported file and line, correct the syntax, then rerun the failing test."
    else:
        cause = (
            f"The test terminated with {exception}; the captured traceback identifies "
            "the failure but does not prove its upstream cause."
        )
        status, confidence = "hypothesis_needs_review", "low"
        next_step = "Inspect the complete traceback and reproduce the failure with the same inputs."
    return {
        "test": failure.get("test"),
        "status": status,
        "confidence": confidence,
        "likely_cause": cause,
        "evidence": evidence,
        "recommended_next_step": next_step,
    }


def investigate_report(
    report: dict[str, Any], *, history_path: str | Path | None = None
) -> dict[str, Any]:
    """Explain diagnostic findings and test failures without changing project files."""
    counts = _history_counts(history_path)
    findings = [
        _finding_investigation(item, counts.get(str(item.get("code")), 0))
        for item in report.get("findings", [])
    ]
    verification = report.get("verification", {})
    failures = verification.get("failures", []) if isinstance(verification, dict) else []
    failure_results = [
        _failure_investigation(item) for item in failures if isinstance(item, dict)
    ]
    return {
        "schema_version": 1,
        "mode": "read_only",
        "summary": {
            "findings_investigated": len(findings),
            "test_failures_investigated": len(failure_results),
            "confirmed_detections": sum(
                item["status"] in {"detected_cause", "detected_condition"}
                for item in findings
            ),
            "hypotheses_requiring_review": sum(
                item["status"] in {"hypothesis_needs_review", "failure_mechanism_identified"}
                for item in findings + failure_results
            ),
        },
        "findings": findings,
        "test_failures": failure_results,
        "limitations": [
            "A traceback location is not necessarily the upstream root cause.",
            "Assertions can fail because of implementation defects, incorrect expectations, or test data.",
            "No source files, dependencies, or tests are modified or executed by this investigator.",
        ],
    }

import json

import pytest

from simba_core.training.corpus import Document
from simba_core.training.corpus_quality import filter_documents
from simba_core.training.intelligence import (
    compare_benchmark_reports,
    diagnose_generation_report,
    write_diagnostics_report,
)


def document(source, text):
    import hashlib
    return Document(source, text, hashlib.sha256(text.encode("utf-8")).hexdigest())


def test_corpus_filter_is_deterministic_and_reports_reasons():
    docs = [
        document("short", "tiny"),
        document("valid", "A useful training document with enough characters."),
        document("bad-encoding", "broken\ufffd text that is long enough for this check"),
        document("control", "invalid\x01 control character in this document"),
    ]
    result = filter_documents(docs, min_characters=20)
    assert [item.source for item in result.accepted] == ["valid"]
    assert result.report["rejected_documents"] == 3
    assert result.report["too_short"] == 1
    assert result.report["replacement_character"] == 1
    assert result.report["control_character"] == 1


def test_corpus_filter_validates_limits():
    with pytest.raises(ValueError):
        filter_documents([], min_characters=0)
    with pytest.raises(ValueError):
        filter_documents([], min_characters=20, max_characters=10)


def test_generation_diagnostics_detect_empty_and_repetition():
    report = diagnose_generation_report({
        "results": [
            {"generated": "alpha alpha alpha", "exact_match": False, "token_f1": 0.2},
            {"generated": "", "exact_match": False, "token_f1": 0.0},
        ]
    }, max_empty_fraction=0.0, max_repetition_ratio=0.5)
    assert report["empty_outputs"] == 1
    assert report["repeated_tokens"] == 2
    assert report["passed"] is False
    assert len(report["warnings"]) == 2


def test_generation_diagnostics_groups_task_metrics_and_writes_json(tmp_path):
    report = diagnose_generation_report({
        "results": [
            {"generated": "answer one", "exact_match": True, "token_f1": 1.0, "task": "language"},
            {"generated": "answer two", "exact_match": False, "token_f1": 0.5, "task": "language"},
        ]
    })
    assert report["by_task"]["language"]["examples"] == 2
    assert report["passed"] is True
    target = write_diagnostics_report(report, tmp_path / "diagnostics.json")
    assert json.loads(target.read_text())["format"] == "simba-intelligence-diagnostics"


def test_generation_diagnostics_rejects_invalid_reports():
    with pytest.raises(ValueError):
        diagnose_generation_report({"results": []})
    with pytest.raises(ValueError):
        diagnose_generation_report({"results": [{"generated": "x", "token_f1": float("nan")}]})
    with pytest.raises(ValueError):
        diagnose_generation_report({"results": [{"generated": "x"}]}, max_empty_fraction=2)


def test_benchmark_comparison_reports_direction():
    result = compare_benchmark_reports(
        {"mean_token_f1": 0.2}, {"mean_token_f1": 0.4}
    )
    assert result["absolute_change"] == pytest.approx(0.2)
    assert result["improved"] is True


def test_benchmark_comparison_rejects_unsupported_metric():
    with pytest.raises(ValueError):
        compare_benchmark_reports({"mean_token_f1": 0.2}, {"mean_token_f1": 0.4}, metric="loss")

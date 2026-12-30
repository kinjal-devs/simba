import pytest

from simba_core.training.capability import (
    audit_contamination,
    audit_tokenizer_coverage,
    summarize_capability_tasks,
)


class TinyTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, tokens, errors="replace"):
        return bytes(tokens).decode("utf-8", errors=errors)


def test_contamination_audit_detects_exact_and_ngram_overlap():
    report = audit_contamination(
        ["the quick brown fox jumps over the lazy dog"],
        [
            "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",
            "a quick brown fox jumps over the lazy dog today",
            "unrelated words only",
        ],
        ngram_size=4,
    )
    assert report["exact_duplicate_count"] == 1
    assert report["documents_with_ngram_overlap"] == 2
    assert report["results"][0]["exact_duplicate"] is True


def test_contamination_audit_validates_input():
    with pytest.raises(ValueError):
        audit_contamination([], [], ngram_size=1)
    with pytest.raises(TypeError):
        audit_contamination([123], [])


def test_tokenizer_coverage_reports_roundtrip_and_efficiency():
    report = audit_tokenizer_coverage(["SIMBA", "नमस्ते"], TinyTokenizer())
    assert report["roundtrip_all"] is True
    assert report["roundtrip_failures"] == 0
    assert report["tokens"] == report["utf8_bytes"]
    assert report["documents"] == 2


def test_tokenizer_coverage_requires_documents():
    with pytest.raises(ValueError):
        audit_tokenizer_coverage([], TinyTokenizer())


def test_capability_summary_groups_reasoning_math_code_and_language():
    report = summarize_capability_tasks({
        "results": [
            {"task": "reasoning", "exact_match": True, "token_f1": 1.0},
            {"task": "math", "exact_match": False, "token_f1": 0.5},
            {"task": "coding", "exact_match": False, "token_f1": 0.25},
            {"task": "language", "exact_match": True, "token_f1": 0.75},
        ]
    })
    assert set(report["by_task"]) == {"reasoning", "math", "coding", "language"}
    assert report["examples"] == 4
    assert report["overall_exact_match_accuracy"] == 0.5


def test_capability_summary_rejects_invalid_rows():
    with pytest.raises(ValueError):
        summarize_capability_tasks({"results": []})
    with pytest.raises(ValueError):
        summarize_capability_tasks({
            "results": [{"task": "math", "exact_match": True, "token_f1": 2.0}]
        })

import json

import pytest

pytest.importorskip("torch")

from simba_core.training.benchmark import _token_f1, load_benchmark


def test_load_benchmark_jsonl(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"prompt": "Question?", "reference": "Answer."}) + "\n")
    assert load_benchmark(path) == [{"prompt": "Question?", "reference": "Answer."}]


def test_load_benchmark_preserves_task_label(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"prompt": "Question?", "reference": "Answer.", "task": "reasoning"}) + "\n")
    assert load_benchmark(path) == [{"prompt": "Question?", "reference": "Answer.", "task": "reasoning"}]


def test_load_benchmark_rejects_empty_reference(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"prompt": "Question?", "reference": " "}) + "\n")
    with pytest.raises(ValueError):
        load_benchmark(path)


def test_token_f1_normalizes_case_and_whitespace():
    assert _token_f1("The answer", "the answer") == 1.0
    assert _token_f1("one two", "one three") == pytest.approx(0.5)

import json

import pytest

pytest.importorskip("torch")

from simba_core.training.language_evaluation import load_prompt_records, text_diagnostics


def test_text_diagnostics_detects_empty_and_repeated_ngrams():
    result = text_diagnostics("Say hello", "hello hello hello hello")
    assert result["word_count"] == 4
    assert result["repeated_trigram_ratio"] > 0
    assert result["empty"] is False
    assert text_diagnostics("x", "   ")["empty"] is True


def test_prompt_suite_loader_validates_and_preserves_categories(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        json.dumps({"prompt": "Write a short story.", "category": "story"}) + "\n"
        + json.dumps({"prompt": "Explain a seed.",}) + "\n",
        encoding="utf-8",
    )
    records = load_prompt_records(path)
    assert records == [
        {"prompt": "Write a short story.", "category": "story"},
        {"prompt": "Explain a seed.", "category": "general"},
    ]


def test_prompt_suite_loader_rejects_empty_prompt(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps({"prompt": "  "}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not be empty"):
        load_prompt_records(path)


def test_prompt_suite_loader_rejects_empty_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one"):
        load_prompt_records(path)

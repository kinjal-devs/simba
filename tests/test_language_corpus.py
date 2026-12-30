import json

import pytest

from simba_core.training.language_corpus import prepare_story_corpus


def test_prepare_tinystories_jsonl_accepts_text_and_story_fields(tmp_path):
    source = tmp_path / "stories.jsonl"
    story = "Once upon a time, a little fox found a bright blue kite. " * 2
    source.write_text(
        "\n".join([
            json.dumps({"text": story}),
            json.dumps({"story": story}),  # exact duplicate after normalization
            json.dumps({"text": "tiny"}),
            json.dumps({"text": "1234567890 !!! ??? " * 5}),
        ]) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared" / "stories.jsonl"

    report = prepare_story_corpus([source], output)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["text"] == story.strip()
    assert report.records_seen == 4
    assert report.records_kept == 1
    assert report.duplicates_removed == 1
    assert report.too_short == 1
    assert report.low_letter_ratio == 1


def test_prepare_story_corpus_is_deterministic_and_supports_json_array(tmp_path):
    source = tmp_path / "stories.json"
    source.write_text(json.dumps([
        {"text": "A curious child planted a seed and watched it grow. " * 2},
        {"story": "A small bird sang softly beside the old garden gate. " * 2},
    ]), encoding="utf-8")
    first = tmp_path / "one.jsonl"
    second = tmp_path / "two.jsonl"

    report1 = prepare_story_corpus([source], first)
    report2 = prepare_story_corpus([source], second)

    assert first.read_bytes() == second.read_bytes()
    assert report1 == report2
    assert report1.records_kept == 2


def test_prepare_story_corpus_rejects_empty_result(tmp_path):
    source = tmp_path / "short.jsonl"
    source.write_text(json.dumps({"text": "short"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable stories"):
        prepare_story_corpus([source], tmp_path / "out.jsonl")


def test_prepare_story_corpus_validates_thresholds(tmp_path):
    with pytest.raises(ValueError, match="max_chars"):
        prepare_story_corpus([], tmp_path / "out.jsonl", min_chars=20, max_chars=10)

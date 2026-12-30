from __future__ import annotations

import json

import pytest

from simba_core.training.corpus import (
    build_manifest,
    load_documents,
    split_documents,
    write_manifest,
)


def test_loads_txt_json_and_jsonl_and_normalizes_text(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("  hello\r\nworld  ", encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([{"text": "alpha"}, "beta"]), encoding="utf-8")
    (tmp_path / "c.jsonl").write_text('{"text":"gamma"}\n"delta"\n\n', encoding="utf-8")
    documents, blanks = load_documents([tmp_path])
    assert [item.text for item in documents] == [
        "hello\nworld", "alpha", "beta", "gamma", "delta"
    ]
    assert blanks == 0


def test_rejects_invalid_jsonl_with_location(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"text":"ok"}\n{broken}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2: invalid JSON"):
        load_documents([path])


def test_deduplicates_before_deterministic_split_and_builds_manifest(tmp_path) -> None:
    rows = [json.dumps({"text": f"document number {index}"}) for index in range(30)]
    rows.append('{"text":"document number 1"}')
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    docs, _ = load_documents([path])
    first = split_documents(docs, validation_fraction=0.2, test_fraction=0.2)
    second = split_documents(reversed(docs), validation_fraction=0.2, test_fraction=0.2)
    manifest = build_manifest(first, validation_fraction=0.2, test_fraction=0.2)
    for name in ("train", "validation", "test"):
        assert sorted(doc.sha256 for doc in getattr(first, name)) == sorted(
            doc.sha256 for doc in getattr(second, name)
        )
    assert first.duplicates_removed == 1
    assert len(first.train) > 0
    assert sum(manifest["counts"].values()) == 30
    write_manifest(tmp_path / "out" / "manifest.json", manifest)
    assert json.loads((tmp_path / "out" / "manifest.json").read_text()) == manifest


def test_split_fraction_validation() -> None:
    with pytest.raises(ValueError, match="less than 1"):
        split_documents([], validation_fraction=0.6, test_fraction=0.4)
    with pytest.raises(ValueError, match="finite"):
        split_documents([], validation_fraction=float("nan"))


def test_no_supported_documents_fails_clearly(tmp_path) -> None:
    (tmp_path / "notes.md").write_text("not a supported corpus format", encoding="utf-8")
    with pytest.raises(ValueError, match="no non-empty documents"):
        load_documents([tmp_path])

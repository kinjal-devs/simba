import json

import pytest

from simba_core.tokenizer import (
    BASE_VOCAB_SIZE,
    BOS_ID,
    EOS_ID,
    BPETrainer,
    Tokenizer,
)
from simba_core.tokenizer.corpus import deduplicate_documents, split_documents


def test_empty_and_plain_byte_round_trip() -> None:
    tokenizer = Tokenizer()
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
    text = "Hello, SIMBA!"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unicode_and_byte_fallback_round_trip() -> None:
    tokenizer = BPETrainer(vocab_size=300, min_frequency=1).train(
        ["नमस्ते दुनिया", "こんにちは", "🙂 café"]
    )
    for text in ("नमस्ते दुनिया", "こんにちは", "🙂 café", "𐍈"):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_training_learns_merges_and_is_deterministic() -> None:
    documents = ["abababab", "abab", "abab"]
    first = BPETrainer(vocab_size=270, min_frequency=2).train(documents)
    second = BPETrainer(vocab_size=270, min_frequency=2).train(documents)
    assert first.vocab_size > BASE_VOCAB_SIZE
    assert first.merges == second.merges
    assert first.decode(first.encode("abababab")) == "abababab"


def test_special_token_wrapping() -> None:
    tokenizer = Tokenizer()
    ids = tokenizer.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID
    assert ids[-1] == EOS_ID
    assert tokenizer.decode(ids) == "hi"


def test_decode_rejects_invalid_ids() -> None:
    tokenizer = Tokenizer()
    with pytest.raises(ValueError, match="out of range"):
        tokenizer.decode([9999])
    with pytest.raises(TypeError, match="integers"):
        tokenizer.decode([True])


def test_save_load_round_trip(tmp_path) -> None:
    tokenizer = BPETrainer(vocab_size=280, min_frequency=1).train(
        ["repeat repeat", "repeat SIMBA"]
    )
    path = tmp_path / "tokenizer" / "simba_tokenizer.json"
    tokenizer.save(path)
    loaded = Tokenizer.load(path)
    sample = "SIMBA tokenizer — नमस्ते 🙂"
    assert loaded.merges == tokenizer.merges
    assert loaded.encode(sample) == tokenizer.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_loader_rejects_incompatible_format(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": "other", "version": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        Tokenizer.load(path)


def test_loader_rejects_invalid_merge_graph(tmp_path) -> None:
    path = tmp_path / "bad-merge.json"
    path.write_text(
        json.dumps(
            {
                "format": "simba-byte-bpe",
                "version": 1,
                "byte_offset": 4,
                "special_tokens": ["<pad>", "<bos>", "<eos>", "<unk>"],
                "merges": [
                    {"left_id": 999, "right_id": 4, "token_bytes_hex": "00"}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not been defined"):
        Tokenizer.load(path)


def test_corpus_deduplication_and_stable_split() -> None:
    docs = deduplicate_documents(["alpha", "alpha", " ", "beta", "gamma"])
    assert docs == ["alpha", "beta", "gamma"]
    first = split_documents(docs, validation_fraction=0.5)
    second = split_documents(docs, validation_fraction=0.5)
    assert first == second
    assert sorted(first[0] + first[1]) == sorted(docs)
    assert not set(first[0]).intersection(first[1])

def test_loader_raises_type_error_for_wrong_json_shapes(tmp_path) -> None:
    path = tmp_path / "wrong-shape.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        Tokenizer.load(path)

    path.write_text(
        json.dumps(
            {
                "format": "simba-byte-bpe",
                "version": 1,
                "byte_offset": 4,
                "special_tokens": ["<pad>", "<bos>", "<eos>", "<unk>"],
                "merges": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="merges must be a list"):
        Tokenizer.load(path)


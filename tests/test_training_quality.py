import json

import pytest

from simba_core.tokenizer import BPETrainer
from simba_core.training.corpus import Document, split_documents
from simba_core.training.quality import audit_dataset, write_quality_report


def make_docs():
    texts = [
        "SIMBA learns patterns from a sequence of tokens. " * 3,
        "A tokenizer maps text into token identifiers. " * 3,
        "Training and evaluation data must remain separate. " * 3,
        "A model predicts the next token from previous context. " * 3,
        "Reproducible experiments record their configuration. " * 3,
        "Held out data measures generalization. " * 3,
    ]
    return [Document(str(i), text, __import__("hashlib").sha256(text.encode()).hexdigest()) for i, text in enumerate(texts)]


def test_audit_reports_split_counts_and_tokenizer_roundtrip(tmp_path):
    docs = make_docs()
    splits = split_documents(docs, validation_fraction=0.2, test_fraction=0.2)
    tokenizer = BPETrainer(vocab_size=280).train(doc.text for doc in splits.train)
    report = audit_dataset(docs, splits, tokenizer=tokenizer)
    assert report["input"]["documents"] == 6
    assert report["tokenizer"]["roundtrip_all_documents"] is True
    assert report["split_overlap"] == {"train_validation": 0, "train_test": 0, "validation_test": 0}
    target = write_quality_report(report, tmp_path / "audit.json")
    assert json.loads(target.read_text())["passed"] is True


def test_audit_warns_when_held_out_splits_empty():
    docs = make_docs()
    splits = split_documents(docs, validation_fraction=0, test_fraction=0)
    report = audit_dataset(docs, splits)
    assert any("validation split is empty" in warning for warning in report["warnings"])
    assert any("test split is empty" in warning for warning in report["warnings"])
    assert report["passed"] is False


def test_audit_detects_duplicate_inputs():
    docs = make_docs()
    docs.append(docs[0])
    splits = split_documents(docs, validation_fraction=0.2, test_fraction=0.2)
    report = audit_dataset(docs, splits)
    assert report["duplicates"]["documents_removed_by_deduplication"] == 1


def test_audit_rejects_empty_corpus():
    docs = make_docs()
    splits = split_documents(docs, validation_fraction=0, test_fraction=0)
    with pytest.raises(ValueError):
        audit_dataset([], splits)

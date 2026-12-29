import pytest

from simba_core.knowledge import KnowledgeStore, evaluate_retrieval


def test_retrieval_evaluation_reports_source_level_metrics(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.add_document("cats", "Cats are mammals and domestic animals.")
    store.add_document("dogs", "Dogs are mammals and loyal domestic animals.")
    store.add_document("birds", "Birds have feathers and wings.")

    report = evaluate_retrieval(
        store,
        [
            {"query": "cats mammals", "relevant_source_ids": ["cats"]},
            {"query": "birds feathers", "relevant_source_ids": ["birds"]},
        ],
        k=2,
    )

    assert report["queries"] == 2
    assert report["mean_precision_at_k"] == pytest.approx(0.5)
    assert report["mean_recall_at_k"] == pytest.approx(1.0)
    assert report["mean_reciprocal_rank"] == pytest.approx(1.0)
    assert report["hit_rate_at_k"] == pytest.approx(1.0)
    assert report["judgement_source"] == "caller_supplied_relevant_source_ids"


def test_retrieval_evaluation_rejects_unlabelled_or_invalid_cases(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    with pytest.raises(ValueError, match="at least one"):
        evaluate_retrieval(store, [])
    with pytest.raises(ValueError, match="relevant_source_ids"):
        evaluate_retrieval(store, [{"query": "cats", "relevant_source_ids": []}])
    with pytest.raises(ValueError, match="k"):
        evaluate_retrieval(store, [{"query": "cats", "relevant_source_ids": ["cats"]}], k=0)

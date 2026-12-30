import pytest

from simba_core.knowledge import KnowledgeStore


def test_add_and_search_returns_citable_source(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3", "user-a")
    assert store.add_document("physics-notes", "Gravity attracts masses.\n\nPhotosynthesis converts light into chemical energy.") == 1
    results = store.search("how does gravity attract masses?")
    assert results[0]["source_id"] == "physics-notes"
    assert results[0]["citation"] == "physics-notes#chunk-0"


def test_namespaces_are_isolated_and_persistent(tmp_path):
    db = tmp_path / "knowledge.sqlite3"
    KnowledgeStore(db, "a").add_document("doc", "SIMBA uses a local transformer engine.")
    other = KnowledgeStore(db, "b")
    assert other.search("transformer") == []
    assert KnowledgeStore(db, "a").search("transformer")


def test_replace_and_delete_document(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.add_document("doc", "The first version describes apples.")
    store.add_document("doc", "The second version describes oranges.")
    assert store.search("apples") == []
    assert store.search("oranges")
    assert store.delete_document("doc") == 1
    assert store.search("oranges") == []


def test_chunking_and_validation(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    text = "alpha " * 50 + "\n\n" + "beta " * 50
    assert store.add_document("long", text, chunk_chars=128) >= 2
    with pytest.raises(ValueError):
        store.search("")
    with pytest.raises(ValueError):
        store.add_document("empty", " ")

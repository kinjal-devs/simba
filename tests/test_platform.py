import time

from simba_core.platform.memory import MemoryStore
from simba_core.platform.models import ModelRegistry
from simba_core.platform.runtime import PlatformRuntime


def test_memory_is_namespaced_and_persistent(tmp_path):
    db = tmp_path / "memory.sqlite3"
    first = MemoryStore(db, "user-a")
    second = MemoryStore(db, "user-b")
    first.put("preference", {"theme": "dark"})
    assert MemoryStore(db, "user-a").get("preference") == {"theme": "dark"}
    assert second.get("preference") is None
    assert first.delete("preference")
    assert not first.delete("preference")


def test_memory_ttl_and_size_validation(tmp_path):
    store = MemoryStore(tmp_path / "m.sqlite3", "u")
    store.put("short", "value", ttl_seconds=0.001)
    time.sleep(0.01)
    assert store.get("short") is None
    try:
        store.put("bad", float("nan"))
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite JSON value accepted")


def test_model_registry_detects_tampering(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    model = root / "tiny.simba"
    model.write_bytes(b"SIMBA-model-test")
    registry = ModelRegistry(root)
    registry.register("tiny", model)
    assert registry.verify("tiny")["ok"]
    model.write_bytes(b"changed")
    assert registry.verify("tiny")["error"] == "hash_mismatch"


def test_registry_rejects_outside_path(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    outside = tmp_path / "outside.simba"
    outside.write_bytes(b"x")
    try:
        ModelRegistry(root).register("outside", outside)
    except ValueError:
        pass
    else:
        raise AssertionError("outside path accepted")


def test_platform_runtime_composes_local_components(tmp_path):
    runtime = PlatformRuntime(tmp_path / "data", "user-1")
    assert runtime.namespace == "user-1"
    assert runtime.providers.names() == []
    assert {item["name"] for item in runtime.tools.describe()} == {"calculator", "unit_converter"}
    assert runtime.tools.invoke("calculator", {"expression": "7 + 4"})["result"] == 11
    assert runtime.knowledge.add_document("source-a", "SIMBA uses local retrieval.") == 1
    results = runtime.knowledge.search("local retrieval")
    assert results[0]["citation"] == "source-a#chunk-0"
    assert runtime.multimodal.adapter_count == 0

    responses = iter([
        {"tool_call": {"name": "calculator", "arguments": {"expression": "6 * 7"}}},
        {"content": "42"},
    ])
    agent = runtime.create_agent(lambda _messages: next(responses))
    result = agent.run("Calculate six times seven")
    assert result["status"] == "complete"
    assert result["content"] == "42"
    assert result["trace"][0]["result"] == 42

    runtime.memory.put("last_task", {"status": "complete"})
    restarted = PlatformRuntime(tmp_path / "data", "user-1")
    assert restarted.memory.get("last_task") == {"status": "complete"}
    assert restarted.knowledge.search("local retrieval")[0]["citation"] == "source-a#chunk-0"


def test_platform_health_checks_databases_and_optional_native_library(tmp_path):
    runtime = PlatformRuntime(tmp_path / "data", "user-1")
    report = runtime.health()
    assert report["checks_are_read_only"] is True
    assert report["network_access_required"] is False
    assert report["status"] == "ok"
    assert report["sqlite_databases"] == {
        "memory": {"ok": True},
        "knowledge": {"ok": True},
    }
    assert report["native_library"]["status"] == "not_configured"
    assert report["components"] == {
        "memory": "ready",
        "knowledge": "ready",
        "tools": 2,
        "multimodal_adapters": 0,
    }

    missing_library = runtime.health(tmp_path / "missing-native.so")
    assert missing_library["status"] == "degraded"
    assert missing_library["native_library"]["status"] == "missing"


def test_platform_health_detects_unreadable_database(tmp_path):
    runtime = PlatformRuntime(tmp_path / "data", "user-1")
    (runtime.data_dir / "knowledge.sqlite3").write_bytes(b"not a sqlite database")

    report = runtime.health()

    assert report["status"] == "degraded"
    assert report["sqlite_databases"]["knowledge"] == {
        "ok": False,
        "error": "database_unreadable",
    }
    assert report["components"]["knowledge"] == "degraded"


def test_platform_health_detects_corrupt_model_manifest(tmp_path):
    runtime = PlatformRuntime(tmp_path / "data", "user-1")
    runtime.models.manifest.write_text("[]", encoding="utf-8")

    report = runtime.health()

    assert report["status"] == "degraded"
    assert report["model_registry"] == {
        "ok": False,
        "error": "registry_unreadable",
    }

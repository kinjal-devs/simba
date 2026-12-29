import json
from pathlib import Path
from simba_core.platform.memory import MemoryStore
from simba_core.platform.models import ModelRegistry
from simba_core.platform.runtime import PlatformRuntime

def test_memory_is_namespaced_and_persistent(tmp_path):
    db = tmp_path / "memory.sqlite3"
    a = MemoryStore(db, "user-a"); b = MemoryStore(db, "user-b")
    a.put("preference", {"theme": "dark"})
    assert MemoryStore(db, "user-a").get("preference") == {"theme": "dark"}
    assert b.get("preference") is None
    assert a.delete("preference") and not a.delete("preference")

def test_memory_ttl_and_size_validation(tmp_path):
    store = MemoryStore(tmp_path / "m.sqlite3", "u")
    store.put("short", "value", ttl_seconds=.001)
    import time; time.sleep(.01)
    assert store.get("short") is None
    try: store.put("bad", float("nan"))
    except ValueError: pass
    else: raise AssertionError("non-finite JSON value accepted")

def test_model_registry_detects_tampering(tmp_path):
    root = tmp_path / "models"; root.mkdir()
    model = root / "tiny.simba"; model.write_bytes(b"SIMBA-model-test")
    registry = ModelRegistry(root)
    registry.register("tiny", model)
    assert registry.verify("tiny")["ok"]
    model.write_bytes(b"changed")
    assert registry.verify("tiny")["error"] == "hash_mismatch"

def test_registry_rejects_outside_path(tmp_path):
    root = tmp_path / "models"; root.mkdir()
    outside = tmp_path / "outside.simba"; outside.write_bytes(b"x")
    try: ModelRegistry(root).register("outside", outside)
    except ValueError: pass
    else: raise AssertionError("outside path accepted")

def test_platform_health_is_read_only_and_reports_no_network(tmp_path):
    runtime = PlatformRuntime(tmp_path / "data", "user-1")
    report = runtime.health()
    assert report["checks_are_read_only"] is True
    assert report["network_access_required"] is False
    assert report["status"] == "ok"

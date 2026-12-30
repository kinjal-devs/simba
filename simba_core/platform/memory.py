"""Namespaced, local SQLite memory with atomic writes and optional expiry."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class MemoryStore:
    def __init__(self, database: str | Path, namespace: str) -> None:
        if not isinstance(namespace, str) or not namespace.strip() or len(namespace) > 128:
            raise ValueError("namespace must contain 1..128 characters")
        self.database = Path(database).expanduser().resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS memories (
                namespace TEXT NOT NULL, key TEXT NOT NULL, value_json TEXT NOT NULL,
                updated_at REAL NOT NULL, expires_at REAL,
                PRIMARY KEY(namespace, key))""")
            connection.execute("CREATE INDEX IF NOT EXISTS memories_expiry ON memories(expires_at)")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=10)
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def put(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        if not isinstance(key, str) or not key.strip() or len(key) > 256:
            raise ValueError("key must contain 1..256 characters")
        if ttl_seconds is not None and (type(ttl_seconds) not in (int, float) or ttl_seconds <= 0):
            raise ValueError("ttl_seconds must be positive")
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 1_000_000:
            raise ValueError("memory value exceeds 1 MiB")
        now = time.time()
        expiry = now + ttl_seconds if ttl_seconds is not None else None
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO memories VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(namespace, key) DO UPDATE SET value_json=excluded.value_json, "
                "updated_at=excluded.updated_at, expires_at=excluded.expires_at",
                (self.namespace, key, encoded, now, expiry),
            )

    def get(self, key: str, default: Any = None) -> Any:
        now = time.time()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value_json, expires_at FROM memories WHERE namespace=? AND key=?",
                (self.namespace, key),
            ).fetchone()
            if row is None:
                return default
            if row[1] is not None and row[1] <= now:
                connection.execute("DELETE FROM memories WHERE namespace=? AND key=?", (self.namespace, key))
                return default
            return json.loads(row[0])

    def delete(self, key: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE namespace=? AND key=?", (self.namespace, key)
            )
            return cursor.rowcount > 0

    def list_keys(self) -> list[str]:
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM memories WHERE namespace=? AND expires_at IS NOT NULL AND expires_at<=?",
                (self.namespace, now),
            )
            rows = connection.execute(
                "SELECT key FROM memories WHERE namespace=? ORDER BY key", (self.namespace,)
            ).fetchall()
            return [row[0] for row in rows]

    def clear(self) -> int:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE namespace=?", (self.namespace,))
            return cursor.rowcount

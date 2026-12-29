"""Persistent local knowledge chunks with deterministic BM25 retrieval."""
from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from pathlib import Path

_TOKEN = re.compile(r"[\w]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN.findall(text)]


class KnowledgeStore:
    """SQLite-backed text knowledge store; no embeddings, services, or network needed."""

    def __init__(self, database: str | Path, namespace: str = "default") -> None:
        if not isinstance(namespace, str) or not namespace.strip() or len(namespace) > 128:
            raise ValueError("namespace must contain 1..128 characters")
        self.database = Path(database).expanduser().resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS knowledge_chunks (
                namespace TEXT NOT NULL, chunk_id TEXT NOT NULL, source_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL, content TEXT NOT NULL, token_count INTEGER NOT NULL,
                PRIMARY KEY(namespace, chunk_id), UNIQUE(namespace, source_id, chunk_index))""")
            db.execute("CREATE INDEX IF NOT EXISTS knowledge_source ON knowledge_chunks(namespace, source_id)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=10)
        db.execute("PRAGMA busy_timeout=10000")
        return db

    @staticmethod
    def _split(text: str, chunk_chars: int) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("document text must be non-empty")
        if not 128 <= chunk_chars <= 8192:
            raise ValueError("chunk_chars must be between 128 and 8192")
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            while len(paragraph) > chunk_chars:
                if current:
                    chunks.append(current)
                    current = ""
                cut = paragraph.rfind(" ", 0, chunk_chars + 1)
                cut = cut if cut > 0 else chunk_chars
                chunks.append(paragraph[:cut].strip())
                paragraph = paragraph[cut:].strip()
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) > chunk_chars and current:
                chunks.append(current)
                current = paragraph
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    def add_document(self, source_id: str, text: str, chunk_chars: int = 1200) -> int:
        if not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 512:
            raise ValueError("source_id must contain 1..512 characters")
        chunks = self._split(text, chunk_chars)
        rows = []
        for index, content in enumerate(chunks):
            digest = hashlib.sha256(f"{self.namespace}\0{source_id}\0{index}\0{content}".encode()).hexdigest()
            rows.append((self.namespace, digest, source_id, index, content, len(_tokens(content))))
        with self._connect() as db:
            db.execute("DELETE FROM knowledge_chunks WHERE namespace=? AND source_id=?", (self.namespace, source_id))
            db.executemany("INSERT INTO knowledge_chunks VALUES (?, ?, ?, ?, ?, ?)", rows)
        return len(rows)

    def search(self, query: str, limit: int = 5) -> list[dict[str, str | int | float]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        terms = list(dict.fromkeys(_tokens(query)))
        if not terms:
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT chunk_id, source_id, chunk_index, content, token_count FROM knowledge_chunks WHERE namespace=?",
                (self.namespace,),
            ).fetchall()
        if not rows:
            return []
        n_docs = len(rows)
        avg_len = sum(row[4] for row in rows) / n_docs or 1.0
        doc_terms = [_tokens(row[3]) for row in rows]
        doc_freq = {term: sum(term in set(tokens) for tokens in doc_terms) for term in terms}
        k1, b = 1.5, 0.75
        ranked = []
        for row, tokens in zip(rows, doc_terms):
            frequencies: dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            for term in terms:
                tf = frequencies.get(term, 0)
                if tf:
                    idf = math.log(1 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                    denom = tf + k1 * (1 - b + b * row[4] / avg_len)
                    score += idf * tf * (k1 + 1) / denom
            if score > 0:
                ranked.append({"chunk_id": row[0], "source_id": row[1], "chunk_index": row[2],
                               "text": row[3], "score": score, "citation": f"{row[1]}#chunk-{row[2]}"})
        ranked.sort(key=lambda item: (-float(item["score"]), str(item["source_id"]), int(item["chunk_index"])))
        return ranked[:limit]

    def delete_document(self, source_id: str) -> int:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM knowledge_chunks WHERE namespace=? AND source_id=?",
                                (self.namespace, source_id))
            return cursor.rowcount

    def list_sources(self) -> list[str]:
        with self._connect() as db:
            rows = db.execute("SELECT DISTINCT source_id FROM knowledge_chunks WHERE namespace=? ORDER BY source_id",
                              (self.namespace,)).fetchall()
        return [row[0] for row in rows]

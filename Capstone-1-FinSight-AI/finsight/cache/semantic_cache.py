"""Semantic cache (Module 6, Session 9).

If a new question is semantically near-identical (cosine >= threshold) to one
answered recently, return the stored answer and skip retrieval + generation.
SQLite + NumPy: free, file-based, no extra server.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np


class SemanticCache:
    def __init__(self, db_path: Path, threshold: float = 0.95, ttl_s: int = 86400):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (id INTEGER PRIMARY KEY, scope TEXT, question TEXT, "
            "embedding BLOB, payload TEXT, created REAL)"
        )
        self._db.commit()

    @staticmethod
    def _norm(vec: list[float]) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n else v

    def lookup(self, embedding: list[float], scope: str = "") -> tuple[dict, float] | None:
        """[W2] TODO - Semantic cache lookup (Module 6, Session 9).

        - Load rows for this `scope` created within the TTL (created >= now - ttl_s).
        - Embeddings are stored L2-normalised as float32 bytes, so cosine = dot product
          (use self._norm on the query and np.frombuffer(blob, dtype=np.float32) on rows).
        - Return (json.loads(payload), similarity) for the best row if similarity >= self.threshold,
          else None. Remember to hold self._lock around database access.
        """
        query = self._norm(embedding)
        now = time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT embedding, payload FROM cache WHERE scope=? AND created>=?",
                (scope, now - self.ttl_s),
            ).fetchall()
        best_payload = None
        best_similarity = -1.0
        for blob, payload in rows:
            stored = np.frombuffer(blob, dtype=np.float32)
            similarity = float(np.dot(query, stored))
            if similarity > best_similarity:
                best_similarity = similarity
                best_payload = json.loads(payload)
        if best_payload is not None and best_similarity >= self.threshold:
            return best_payload, best_similarity
        return None

    def store(self, question: str, embedding: list[float], payload: dict, scope: str = "") -> None:
        """[W2] TODO - INSERT (scope, question, normalised embedding bytes, json payload, time.time())."""
        vector = self._norm(embedding).astype(np.float32)
        with self._lock:
            self._db.execute(
                "INSERT INTO cache (scope, question, embedding, payload, created) VALUES (?, ?, ?, ?, ?)",
                (scope, question, vector.tobytes(), json.dumps(payload), time.time()),
            )
            self._db.commit()

    def clear(self) -> int:
        with self._lock:
            n = self._db.execute("DELETE FROM cache").rowcount
            self._db.commit()
        return n

    def size(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

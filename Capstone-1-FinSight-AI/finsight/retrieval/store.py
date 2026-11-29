"""Chroma vector store + BM25 keyword index.

Chroma is the single source of truth (vectors, text, metadata). The BM25 index is
rebuilt from Chroma in memory, which keeps both indexes consistent with zero
extra infrastructure.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from finsight.ingestion.chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "on",
    "for",
    "is",
    "was",
    "what",
    "how",
    "did",
    "does",
    "by",
    "with",
    "as",
    "at",
    "its",
    "it",
    "be",
    "are",
    "were",
    "from",
    "that",
    "this",
    "which",
    "their",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk_id: str
    text: str
    metadata: dict
    score: float = 0.0
    scores: dict = field(default_factory=dict)  # per-stage scores for explainability


class VectorStore:
    def __init__(self, persist_dir: Path, collection: str):
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._col = self._client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self._lock = threading.Lock()
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []
        self._bm25_meta: list[dict] = []
        self._rebuild_bm25()

    # ---- writes ---------------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        with self._lock:
            self._col.upsert(
                ids=[c.chunk_id for c in chunks],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=[c.metadata for c in chunks],
            )
        self._rebuild_bm25()

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            ids = self._col.get(where={"doc_id": doc_id})["ids"]
            if ids:
                self._col.delete(ids=ids)
        self._rebuild_bm25()
        return len(ids)

    def _rebuild_bm25(self) -> None:
        with self._lock:
            data = self._col.get(include=["documents", "metadatas"])
            self._bm25_ids = data["ids"]
            self._bm25_docs = data["documents"] or []
            self._bm25_meta = data["metadatas"] or []
            corpus = [tokenize(d) for d in self._bm25_docs]
            self._bm25 = BM25Okapi(corpus) if corpus else None

    # ---- reads ------------------------------------------------------------------------
    def count(self) -> int:
        return self._col.count()

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for meta in self._bm25_meta:
            d = docs.setdefault(
                meta["doc_id"],
                {"doc_id": meta["doc_id"], "title": meta["title"], "source": meta["source"], "chunks": 0, "pages": set()},
            )
            d["chunks"] += 1
            d["pages"].add(meta["page"])
        return [{**d, "pages": len(d["pages"])} for d in sorted(docs.values(), key=lambda x: x["title"])]

    def dense_search(self, query_embedding: list[float], k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        """[W1] TODO - Semantic search with Chroma (Module 6, Session 3: vector databases).

        - Return [] if the collection is empty.
        - Query self._col with `query_embeddings=[query_embedding]`, n_results=min(k, count).
        - If doc_ids is given, filter with where={"doc_id": {"$in": doc_ids}}.
        - Chroma returns cosine *distance*; convert to similarity = 1 - distance.
        - Return Hit(chunk_id, text, metadata, score=similarity, scores={"dense": similarity}).
        """
        if self.count() == 0 or k <= 0:
            return []
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        data = self._col.query(**kwargs)
        hits: list[Hit] = []
        ids = data["ids"][0] if data["ids"] else []
        docs = data["documents"][0] if data["documents"] else []
        metas = data["metadatas"][0] if data["metadatas"] else []
        distances = data["distances"][0] if data["distances"] else []
        for chunk_id, doc, meta, distance in zip(ids, docs, metas, distances, strict=False):
            similarity = 1.0 - float(distance)
            hits.append(Hit(chunk_id, doc, meta, similarity, {"dense": similarity}))
        return hits

    def sparse_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        """[W1] TODO - BM25 keyword search (Module 6, Session 4: hybrid retrieval).

        - Return [] if self._bm25 is None.
        - Score with self._bm25.get_scores(tokenize(query)).
        - Return the top-k chunks with score > 0, honouring the optional doc_ids filter.
          Use self._bm25_ids / self._bm25_docs / self._bm25_meta to build each Hit,
          with scores={"bm25": score}.
        """
        if self._bm25 is None or k <= 0:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        hits: list[Hit] = []
        for i in ranked:
            score = float(scores[i])
            if score <= 0:
                continue
            meta = self._bm25_meta[i]
            if doc_ids and meta["doc_id"] not in doc_ids:
                continue
            hits.append(Hit(self._bm25_ids[i], self._bm25_docs[i], meta, score, {"bm25": score}))
            if len(hits) >= k:
                break
        return hits

"""Hybrid retrieval: dense (semantic) + BM25 (exact terms like 'GNPA', 'CRAR'),
fused with Reciprocal Rank Fusion, then optionally re-ranked by a cross-encoder.

Why hybrid? Financial questions mix meaning ("how healthy is the loan book") with
exact jargon/numbers ("Gross NPA FY25") - neither retriever alone handles both.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from finsight.retrieval.store import Hit

log = logging.getLogger(__name__)


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """[W1] TODO - Reciprocal Rank Fusion.

    score(chunk) = sum over every list containing it of 1 / (k + rank), rank starting at 1.
      - Merge hits by chunk_id (a chunk found by BOTH retrievers must appear once).
      - Merge the per-stage `scores` dicts and add scores["rrf"] = fused score.
      - Return the hits sorted by fused score, highest first.
    """
    merged: dict[str, Hit] = {}
    rrf_scores: dict[str, float] = {}
    for result_list in result_lists:
        for rank, hit in enumerate(result_list, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            if hit.chunk_id not in merged:
                merged[hit.chunk_id] = hit
            else:
                merged[hit.chunk_id].scores.update(hit.scores)
    for chunk_id, score in rrf_scores.items():
        merged[chunk_id].score = score
        merged[chunk_id].scores["rrf"] = score
    return sorted(merged.values(), key=lambda hit: hit.score, reverse=True)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)
    except Exception as exc:  # optional dependency
        log.info("Reranker disabled (%s). Install requirements-ml.txt to enable it.", exc)
        return None


class Reranker:
    def __init__(self, model_name: str, enabled: bool = True):
        self.model = _load_cross_encoder(model_name) if enabled else None

    @property
    def active(self) -> bool:
        return self.model is not None

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """[W1] TODO (optional until W2) - Cross-encoder re-ranking.

        - If no model is loaded (self.model is None) or hits is empty: return hits[:top_k].
        - Otherwise score every (query, hit.text) pair with self.model.predict(...),
          store it in hit.scores["rerank"] and hit.score, sort descending, return top_k.
        """
        if not self.model or not hits:
            return hits[:top_k]
        scores = self.model.predict([(query, hit.text) for hit in hits])
        for hit, score in zip(hits, scores, strict=False):
            value = float(score)
            hit.scores["rerank"] = value
            hit.score = value
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]

"""FinSight query engine - the full RAG flow in one place.

question
  -> injection guardrail -> PII masking
  -> embed -> semantic cache lookup ............................ (hit: return)
  -> hybrid retrieval (dense + BM25 -> RRF) -> cross-encoder rerank
  -> model router (small vs strong) -> grounded generation
  -> citation validation (1 self-correction retry) -> PII mask + advice disclaimer
  -> cache store -> metrics
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from finsight.analytics.entities import extract_entities
from finsight.cache.semantic_cache import SemanticCache
from finsight.config import Settings, get_settings
from finsight.guardrails import pii, policy
from finsight.ingestion.chunker import chunk_document
from finsight.ingestion.loaders import SUPPORTED_EXTENSIONS, doc_id_for, load_document
from finsight.llm.providers import Embedder, LLMError, build_chat_model, build_embedder
from finsight.llm.router import ModelRouter, score_complexity
from finsight.observability import metrics as M
from finsight.rag.prompts import PROMPT_VERSION, build_messages, build_rewrite_messages
from finsight.retrieval.hybrid import Reranker, reciprocal_rank_fusion
from finsight.retrieval.store import VectorStore

log = logging.getLogger(__name__)

NOT_FOUND = "I could not find this in the provided documents."


class GuardrailViolation(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    source: str
    page: int
    section: str
    snippet: str
    scores: dict


@dataclass
class QueryResult:
    answer: str
    citations: list[Citation]
    grounded: bool
    model: str = ""
    tier: str = ""
    route_reasons: list[str] = field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float | None = None
    pii_masked: dict = field(default_factory=dict)
    advice_disclaimer: bool = False
    latency_ms: int = 0
    tokens: dict = field(default_factory=dict)
    rewritten_question: str | None = None
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


class FinSightEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        router: ModelRouter | None = None,
        store: VectorStore | None = None,
        cache: SemanticCache | None = None,
        reranker: Reranker | None = None,
    ):
        self.s = settings or get_settings()
        self.embedder = embedder or build_embedder(self.s)
        self.router = router or ModelRouter(
            build_chat_model(self.s.small_provider, self.s.small_model, self.s),
            build_chat_model(self.s.strong_provider, self.s.strong_model, self.s),
        )
        self.store = store or VectorStore(self.s.chroma_dir, self.s.collection)
        self.cache = cache or SemanticCache(self.s.cache_db, self.s.cache_threshold, self.s.cache_ttl_s)
        self.reranker = reranker or Reranker(self.s.reranker_model, self.s.reranker_enabled)
        M.INDEXED_CHUNKS.set(self.store.count())

    # ------------------------------------------------------------------ ingestion
    def ingest_file(self, path: Path) -> dict:
        doc = load_document(path)
        chunks = chunk_document(doc, self.s.chunk_size, self.s.chunk_overlap)
        if not chunks:
            raise ValueError(f"{path.name}: no indexable text found")
        self.store.delete_document(doc.doc_id)  # re-ingest = replace, never duplicate
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.upsert(chunks, embeddings)
        self.cache.clear()  # answers may change once the corpus changes
        M.INDEXED_CHUNKS.set(self.store.count())
        entities = extract_entities(" ".join(p.text for p in doc.pages)[:20000])
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "source": doc.source,
            "pages": len(doc.pages),
            "chunks": len(chunks),
            "tables": sum(1 for c in chunks if c.metadata["type"] == "table"),
            "entities_sample": entities[:15],
        }

    def ingest_directory(self, directory: Path, skip_existing: bool = False) -> list[dict]:
        """Ingest every supported file. skip_existing=True makes it resumable: documents already in the
        index are skipped, so an interrupted run (e.g. a pod restart) completes on the next attempt."""
        existing = {d["doc_id"] for d in self.store.documents()} if skip_existing else set()
        results = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith("README"):
                if doc_id_for(path) in existing:
                    continue
                log.info("Ingesting %s", path)
                results.append(self.ingest_file(path))
        return results

    def delete_document(self, doc_id: str) -> int:
        n = self.store.delete_document(doc_id)
        self.cache.clear()
        M.INDEXED_CHUNKS.set(self.store.count())
        return n

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, query_embedding: list[float], doc_ids: list[str] | None = None):
        """[W1] TODO - Hybrid retrieval.

        dense_search (top_k_dense) + sparse_search (top_k_sparse) -> reciprocal_rank_fusion (rrf_k)
        -> reranker.rerank on the first top_k_dense fused hits -> return top_k_final hits.
        All k values are in self.s (Settings).
        """
        dense = self.store.dense_search(query_embedding, self.s.top_k_dense, doc_ids)
        sparse = self.store.sparse_search(question, self.s.top_k_sparse, doc_ids)
        fused = reciprocal_rank_fusion([dense, sparse], self.s.rrf_k)
        reranked = self.reranker.rerank(question, fused[: self.s.top_k_dense], self.s.top_k_final)
        return reranked[: self.s.top_k_final]

    # ------------------------------------------------------------------ memory
    def rewrite_query(self, question: str, history: list[dict] | None) -> str:
        """[W2] TODO - Conversation memory + query rewriting (Module 6, Sessions 4 & 6).

        Turn a follow-up such as "And in Q1 FY2025-26?" into a standalone question.
          - No history -> return the question unchanged (and make NO LLM call).
          - Otherwise call the SMALL tier with build_rewrite_messages(question, history), temperature 0.
          - Use the first line of the reply, stripped of quotes. If it is empty or longer than 500 characters,
            or the LLM call raises LLMError, return the original question.
        """
        if not history:
            return question
        try:
            response, _ = self.router.chat("small", build_rewrite_messages(question, history), temperature=0.0)
        except LLMError:
            return question
        rewritten = response.text.splitlines()[0].strip().strip("\"'")
        if not rewritten or len(rewritten) > 500:
            return question
        return rewritten

    # ------------------------------------------------------------------ query
    def query(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        use_cache: bool = True,
        force_tier: str | None = None,
        history: list[dict] | None = None,
    ) -> QueryResult:
        """Answer a question. Build it in two steps:

        [W1] TODO - minimum viable RAG:
          1. q_emb = self.embedder.embed_query(question)
          2. hits = self.retrieve(question, q_emb, doc_ids); if no hits -> return QueryResult(answer=NOT_FOUND, ...)
          3. resp, tier = self.router.chat("small", build_messages(question, hits), temperature=self.s.temperature)
          4. Return QueryResult with the answer and a Citation for every retrieved hit.

        [W2] TODO - make it production-grade (tests/test_engine.py describes every behaviour):
          a. Input guardrails: if self.s.injection_blocking and policy.detect_injection(...).blocked
             -> M.GUARDRAIL.labels("prompt_injection").inc() and raise GuardrailViolation("prompt_injection", ...)
             PII-mask the question (pii.mask_pii) BEFORE embedding it or sending it to any LLM.
          b. Memory: PII-mask every history turn too, then q = self.rewrite_query(masked_question, history).
             Set result.rewritten_question when q differs from the masked question. Use q from here on.
          c. Semantic cache: lookup with scope=",".join(sorted(doc_ids or [])); on hit return the cached
             QueryResult with cache_hit=True (rebuild Citation objects from dicts). Count hits/misses in M.CACHE.
          d. Routing: decision = score_complexity(q); tier = force_tier or decision.tier; M.ROUTE.labels(tier).inc()
          e. Refusal escalation: if the SMALL tier refuses, ask the strong tier once before answering NOT_FOUND
             (add a route reason containing "escalated").
          f. Grounding: report = policy.validate_citations(resp.text, len(hits)). If not grounded, retry ONCE on the
             "strong" tier with build_messages(..., retry=True). Strip invalid citations; if refused, answer = NOT_FOUND;
             if still ungrounded, M.UNGROUNDED.inc() and append a visible "could not be fully verified" warning.
          g. Output guardrails: PII-mask the answer; if policy.is_advice_request(q) append policy.DISCLAIMER.
          h. Only include citations whose number was actually cited. Fill model, tier, route_reasons, tokens,
             pii_masked, advice_disclaimer, rewritten_question, latency_ms.
          i. Store grounded answers in the cache. Record M.LLM_LATENCY, M.LLM_TOKENS and M.QUERY_LATENCY.
        """
        start = time.perf_counter()
        if self.s.injection_blocking:
            check = policy.detect_injection(question)
            if check.blocked:
                M.GUARDRAIL.labels("prompt_injection").inc()
                raise GuardrailViolation("prompt_injection", "Prompt injection detected")

        pii_result = pii.mask_pii(question) if self.s.pii_masking else pii.PIIResult(question, {})
        masked_question = pii_result.text
        masked_history = None
        if history:
            masked_history = [{**turn, "content": pii.mask_pii(str(turn.get("content", ""))).text} for turn in history]
        rewritten = masked_question
        if history:
            rewritten = self.rewrite_query(masked_question, masked_history)

        q_emb = self.embedder.embed_query(rewritten)
        scope = ",".join(sorted(doc_ids or []))
        if use_cache and self.s.cache_enabled:
            cached = self.cache.lookup(q_emb, scope)
            if cached:
                payload, similarity = cached
                M.CACHE.labels("hit").inc()
                citations = [Citation(**citation) for citation in payload.get("citations", [])]
                result = QueryResult(
                    answer=payload["answer"],
                    citations=citations,
                    grounded=payload["grounded"],
                    model=payload.get("model", ""),
                    tier=payload.get("tier", ""),
                    route_reasons=payload.get("route_reasons", []),
                    cache_hit=True,
                    cache_similarity=similarity,
                    pii_masked=pii_result.found,
                    advice_disclaimer=payload.get("advice_disclaimer", False),
                    latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
                    tokens=payload.get("tokens", {}),
                    rewritten_question=rewritten if rewritten != masked_question else None,
                    prompt_version=payload.get("prompt_version", PROMPT_VERSION),
                )
                M.QUERY_LATENCY.observe(time.perf_counter() - start)
                return result
            M.CACHE.labels("miss").inc()

        hits = self.retrieve(rewritten, q_emb, doc_ids)
        if not hits:
            M.QUERY_LATENCY.observe(time.perf_counter() - start)
            return QueryResult(
                answer=NOT_FOUND,
                citations=[],
                grounded=True,
                pii_masked=pii_result.found,
                rewritten_question=rewritten if rewritten != masked_question else None,
                latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            )

        decision = score_complexity(rewritten)
        tier = force_tier or decision.tier
        M.ROUTE.labels(tier).inc()
        route_reasons = list(decision.reasons)

        try:
            resp, used_tier = self.router.chat(tier, build_messages(rewritten, hits), temperature=self.s.temperature)
        except LLMError as exc:
            M.QUERY_LATENCY.observe(time.perf_counter() - start)
            raise exc

        tier = used_tier
        if policy.REFUSAL_MARKER in resp.text.lower() and tier == "small":
            try:
                strong_resp, strong_tier = self.router.chat(
                    "strong", build_messages(rewritten, hits), temperature=self.s.temperature
                )
                resp = strong_resp
                tier = strong_tier
                route_reasons.append("escalated small-tier refusal to strong tier")
            except LLMError:
                pass

        report = policy.validate_citations(resp.text, len(hits))
        if not report.grounded:
            try:
                retry_resp, retry_tier = self.router.chat(
                    "strong", build_messages(rewritten, hits, retry=True), temperature=self.s.temperature
                )
                resp = retry_resp
                tier = retry_tier
                report = policy.validate_citations(resp.text, len(hits))
            except LLMError:
                report = policy.validate_citations(resp.text, len(hits))

        if report.invalid:
            resp.text = policy.strip_invalid_citations(resp.text, report.invalid)
        if report.refused:
            answer = NOT_FOUND
        else:
            answer = resp.text
        if not report.grounded:
            M.UNGROUNDED.inc()
            if answer != NOT_FOUND:
                answer += "\n\n> Note: this answer could not be fully verified against the provided sources."

        pii_answer = pii.mask_pii(answer) if self.s.pii_masking else pii.PIIResult(answer, {})
        answer = pii_answer.text
        advice = policy.is_advice_request(rewritten)
        if advice:
            answer += policy.DISCLAIMER

        cited_numbers = policy.validate_citations(answer, len(hits)).cited
        citations = []
        for n in cited_numbers:
            hit = hits[n - 1]
            metadata = hit.metadata
            citations.append(
                Citation(
                    n=n,
                    doc_id=metadata["doc_id"],
                    title=metadata["title"],
                    source=metadata["source"],
                    page=metadata["page"],
                    section=metadata.get("section", ""),
                    snippet=hit.text,
                    scores=hit.scores,
                )
            )

        tokens_used = {
            "prompt": resp.prompt_tokens,
            "completion": resp.completion_tokens,
        }
        result = QueryResult(
            answer=answer,
            citations=citations,
            grounded=report.grounded,
            model=resp.model,
            tier=tier,
            route_reasons=route_reasons,
            pii_masked=pii_result.found,
            advice_disclaimer=advice,
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            tokens=tokens_used,
            rewritten_question=rewritten if rewritten != masked_question else None,
        )
        if report.grounded and use_cache and self.s.cache_enabled:
            self.cache.store(
                rewritten,
                q_emb,
                {
                    "answer": result.answer,
                    "citations": [citation.__dict__ for citation in citations],
                    "grounded": result.grounded,
                    "model": result.model,
                    "tier": result.tier,
                    "route_reasons": result.route_reasons,
                    "advice_disclaimer": result.advice_disclaimer,
                    "tokens": result.tokens,
                    "prompt_version": result.prompt_version,
                },
                scope,
            )
        M.LLM_LATENCY.labels(resp.model).observe(resp.latency_s)
        M.LLM_TOKENS.labels(resp.model, "prompt").inc(resp.prompt_tokens)
        M.LLM_TOKENS.labels(resp.model, "completion").inc(resp.completion_tokens)
        M.QUERY_LATENCY.observe(time.perf_counter() - start)
        return result

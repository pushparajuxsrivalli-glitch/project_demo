"""
MediGraph AI — Re-Ranker
==========================
Cross-encoder re-ranking layer that sits between retrieval and generation
in both the Medical RAG and Insurance RAG pipelines.

Architecture
------------
Retrieval pipelines (dense, sparse, or hybrid) return candidates sorted by
approximate similarity — but approximate similarity is not the same as
relevance to the actual query intent.  A re-ranker applies a more expensive
but more accurate relevance model to a small candidate set (typically 20–30
docs) and returns the top-k truly most-relevant chunks.

Two re-ranking strategies are supported and auto-selected based on
availability:

  Strategy 1 — Cross-Encoder (default, preferred)
  ─────────────────────────────────────────────────
  Uses a SBERT cross-encoder model (ms-marco-MiniLM-L-6-v2 by default).
  The model jointly encodes the (query, document) pair, producing a
  relevance score that is substantially more accurate than cosine similarity
  of independently encoded vectors.

  Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    - 22 MB, runs on CPU in ~5ms per pair
    - trained on MS MARCO passage retrieval (65M QA pairs)
    - accurate for medical and factual passage ranking

  Strategy 2 — Bi-Encoder Re-Scoring (fallback)
  ───────────────────────────────────────────────
  If the cross-encoder is unavailable (package not installed or model
  download fails), falls back to re-scoring with the same BGE bi-encoder
  already used for retrieval, but now using the FULL query (with BGE
  retrieval instruction prefix) against the full document text.  This
  produces more accurate scores than the initial retrieval pass because:
    (a) the initial retrieval may use truncated vectors
    (b) the BGE instruction prefix is applied correctly here

  Strategy 3 — Cohere Rerank API (optional premium)
  ──────────────────────────────────────────────────
  If COHERE_API_KEY is set and RERANKER_USE_COHERE=true, uses the
  Cohere Rerank v3.5 API for the highest-quality re-ranking.
  Requires network access and consumes Cohere API credits.
  Use for production deployments where accuracy matters most.

Fusion with Retrieval
─────────────────────
The re-ranker is applied AFTER HybridRetriever fuses dense + sparse results.
The typical call chain is:

  HybridRetriever.retrieve()        → 20–30 candidates (RRF-fused)
        ↓
  Reranker.rerank()                 → top 5–8 final results
        ↓
  LLM context assembly              → inject top-k into prompt

This two-stage approach (retrieve many → rerank to few) is the standard
retrieve-and-rerank pattern, which consistently outperforms naive dense-only
retrieval on RAG benchmarks.

Score Normalisation
───────────────────
Cross-encoder raw logit scores are converted to [0, 1] via sigmoid
normalisation.  Bi-encoder scores are already cosine similarities in [-1, 1]
and are linearly mapped to [0, 1].  The final rerank_score field is always
in [0, 1] so downstream agents can threshold it uniformly.

Configuration
─────────────
  RERANKER_MODEL          cross-encoder model name (default: ms-marco-MiniLM-L-6-v2)
  RERANKER_USE_COHERE     "true" | "false" (default: false)
  RERANKER_DEVICE         "cpu" | "cuda" (default: cpu)
  RERANKER_BATCH_SIZE     batch size for cross-encoder inference (default: 32)
  RERANKER_MIN_SCORE      minimum rerank score to include in output (default: 0.05)

Integration Points
──────────────────
  MedicalRAGPipeline._retrieve()          ← optional rerank=True flag
  InsuranceRAGPipeline._retrieve()        ← optional rerank=True flag
  HybridRetriever.retrieve()             ← can post-process with reranker
  MedicalKnowledgeAgent._retrieve_all()  ← enriched retrieval pipeline

Usage
─────
    from backend.rag.reranker import Reranker, RerankResult

    reranker = Reranker()

    results = await reranker.rerank(
        query="dengue fever platelet count treatment",
        candidates=[
            {"document": "...", "doc_id": "...", "metadata": {...}},
            ...
        ],
        top_k=5,
    )

    for r in results:
        print(f"[{r.rerank_score:.4f}] {r.document[:80]}")

    # Or use the convenience wrappers:
    from backend.rag.reranker import rerank_medical, rerank_insurance

    top_chunks = await rerank_medical(
        query="dengue fever platelet treatment",
        candidates=hybrid_results,
        top_k=5,
    )
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.reranker")

# ── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_CROSS_ENCODER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)
RERANKER_DEVICE    = os.getenv("RERANKER_DEVICE", "cpu")
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "32"))
RERANKER_MIN_SCORE  = float(os.getenv("RERANKER_MIN_SCORE", "0.05"))
USE_COHERE_RERANK   = os.getenv("RERANKER_USE_COHERE", "false").lower() == "true"
COHERE_RERANK_MODEL = "rerank-v3.5"

# BGE query instruction prefix (used in bi-encoder fallback)
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RerankResult:
    """
    A single document after re-ranking.

    Carries both the re-ranker score and original retrieval scores so
    downstream consumers can inspect both signals.
    """
    doc_id:        str
    document:      str
    rerank_score:  float              # final re-rank score in [0, 1]
    original_score: float = 0.0      # score from the upstream retriever
    original_rank:  int   = 0        # rank before re-ranking (1-based)
    rerank_rank:    int   = 0        # rank after re-ranking (1-based)
    metadata:       dict  = field(default_factory=dict)
    strategy:       str   = "unknown"   # cross_encoder | bi_encoder | cohere

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id":         self.doc_id,
            "document":       self.document,
            "rerank_score":   round(self.rerank_score, 6),
            "original_score": round(self.original_score, 4),
            "original_rank":  self.original_rank,
            "rerank_rank":    self.rerank_rank,
            "metadata":       self.metadata,
            "strategy":       self.strategy,
        }

    def to_rag_chunk(self) -> dict[str, Any]:
        """Convert to the dict format expected by RAG pipeline consumers."""
        return {
            "document":   self.document,
            "similarity": self.rerank_score,
            "metadata":   self.metadata,
            "doc_id":     self.doc_id,
        }


@dataclass
class RerankStats:
    """Telemetry for a single re-ranking call."""
    query:          str
    n_candidates:   int
    n_returned:     int
    strategy:       str
    latency_ms:     float = 0.0
    min_score:      float = 0.0
    max_score:      float = 0.0
    mean_score:     float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query":        self.query[:60],
            "n_candidates": self.n_candidates,
            "n_returned":   self.n_returned,
            "strategy":     self.strategy,
            "latency_ms":   round(self.latency_ms, 1),
            "score_range":  f"{self.min_score:.3f}–{self.max_score:.3f}",
        }


# ══════════════════════════════════════════════════════════════════════════════
#  CROSS-ENCODER BACKEND
# ══════════════════════════════════════════════════════════════════════════════

class CrossEncoderBackend:
    """
    Wraps sentence-transformers CrossEncoder for synchronous batch inference.

    The CrossEncoder model jointly encodes (query, document) pairs and
    outputs a relevance logit.  We apply sigmoid to get a [0, 1] score.

    Lazy model loading — the model is not downloaded until first use.
    """

    def __init__(
        self,
        model_name: str  = DEFAULT_CROSS_ENCODER_MODEL,
        device:     str  = RERANKER_DEVICE,
        batch_size: int  = RERANKER_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.device     = device
        self.batch_size = batch_size
        self._model     = None
        self._loaded    = False
        self._load_error: Optional[str] = None

    def _load_sync(self) -> None:
        """Load the CrossEncoder model (synchronous, runs in thread)."""
        try:
            from sentence_transformers import CrossEncoder  # noqa
            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,
            )
            self._loaded = True
            log.info("CrossEncoder loaded: %s on %s", self.model_name, self.device)
        except ImportError:
            self._load_error = (
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
            log.warning("CrossEncoder unavailable: %s", self._load_error)
        except Exception as exc:
            self._load_error = str(exc)
            log.warning("CrossEncoder load failed: %s — will use bi-encoder fallback", exc)

    async def load(self) -> bool:
        """Async wrapper around model loading. Returns True if loaded."""
        if self._loaded or self._load_error:
            return self._loaded
        await asyncio.to_thread(self._load_sync)
        return self._loaded

    def score_sync(
        self,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """
        Score (query, doc) pairs synchronously.

        Returns a list of relevance scores in [0, 1] (sigmoid-normalised).
        """
        if not self._loaded or self._model is None:
            raise RuntimeError("CrossEncoder not loaded.")

        pairs = [[query, doc] for doc in documents]
        raw_scores: list[float] = []

        # process in batches to manage memory
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start: start + self.batch_size]
            scores = self._model.predict(batch, show_progress_bar=False)
            raw_scores.extend(scores.tolist() if hasattr(scores, "tolist") else list(scores))

        # sigmoid normalisation: logit → [0, 1]
        normalised = [1.0 / (1.0 + math.exp(-s)) for s in raw_scores]
        return normalised

    async def score(self, query: str, documents: list[str]) -> list[float]:
        """Async wrapper around synchronous batch scoring."""
        return await asyncio.to_thread(self.score_sync, query, documents)

    @property
    def available(self) -> bool:
        return self._loaded

    def __repr__(self) -> str:
        status = "ready" if self._loaded else (f"error: {self._load_error}" if self._load_error else "unloaded")
        return f"<CrossEncoderBackend model={self.model_name} [{status}]>"


# ══════════════════════════════════════════════════════════════════════════════
#  BI-ENCODER FALLBACK BACKEND
# ══════════════════════════════════════════════════════════════════════════════

class BiEncoderFallbackBackend:
    """
    Falls back to the shared EmbeddingGenerator for re-ranking when the
    cross-encoder is unavailable.

    Re-scores all (query, doc) pairs by computing full cosine similarity
    between the BGE query embedding (with instruction prefix) and document
    embedding.  More accurate than the initial retrieval pass because we
    always apply the full instruction prefix here.
    """

    async def score(self, query: str, documents: list[str]) -> list[float]:
        """
        Returns cosine similarity scores in [0, 1] for each (query, doc) pair.
        """
        try:
            from backend.rag.embedding_generator import embedder  # noqa

            # embed query with instruction prefix
            q_vec = await embedder.embed_query(query)

            # embed all documents
            d_vecs = await embedder.embed_documents(documents)

            if not d_vecs or len(d_vecs) != len(documents):
                return [0.5] * len(documents)

            scores = [
                max(0.0, embedder.cosine_similarity(q_vec, d))
                for d in d_vecs
            ]
            return scores

        except Exception as exc:
            log.warning("BiEncoder fallback scoring failed: %s", exc)
            return [0.5] * len(documents)

    @property
    def available(self) -> bool:
        return True  # always available as long as embedder works

    def __repr__(self) -> str:
        return "<BiEncoderFallbackBackend>"


# ══════════════════════════════════════════════════════════════════════════════
#  COHERE RERANK BACKEND (optional premium)
# ══════════════════════════════════════════════════════════════════════════════

class CohereRerankBackend:
    """
    Uses the Cohere Rerank API (rerank-v3.5) for highest-quality re-ranking.

    Requires COHERE_API_KEY and RERANKER_USE_COHERE=true.
    Not suitable for high-frequency calls due to API rate limits.
    Best used selectively for high-stakes retrieval (e.g. doctor-review cases).
    """

    def __init__(self) -> None:
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import cohere  # noqa
                self._client = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))
            except Exception as exc:
                log.warning("Cohere client init failed: %s", exc)
        return self._client

    async def score(
        self,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """
        Returns Cohere relevance scores normalised to [0, 1].
        Preserves original document order in the returned scores list.
        """
        client = self._get_client()
        if not client:
            return [0.5] * len(documents)

        def _call():
            resp = client.rerank(
                model=COHERE_RERANK_MODEL,
                query=query,
                documents=documents,
                top_n=len(documents),
                return_documents=False,
            )
            return resp

        try:
            resp = await asyncio.to_thread(_call)
        except Exception as exc:
            log.warning("Cohere rerank API call failed: %s", exc)
            return [0.5] * len(documents)

        # cohere returns results in relevance order; we need index-aligned scores
        scores = [0.0] * len(documents)
        for item in resp.results:
            if 0 <= item.index < len(documents):
                scores[item.index] = float(item.relevance_score)

        return scores

    @property
    def available(self) -> bool:
        return bool(os.getenv("COHERE_API_KEY")) and USE_COHERE_RERANK

    def __repr__(self) -> str:
        return f"<CohereRerankBackend available={self.available}>"


# ══════════════════════════════════════════════════════════════════════════════
#  RERANKER  (main public class)
# ══════════════════════════════════════════════════════════════════════════════

class Reranker:
    """
    Two-stage retrieval re-ranker for the MediGraph RAG pipelines.

    Strategy auto-selection (checked in priority order):
      1. Cohere Rerank API  — if RERANKER_USE_COHERE=true and key available
      2. CrossEncoder       — if sentence-transformers is installed
      3. BiEncoder fallback — always available

    The chosen strategy is logged at first use and cached for the process
    lifetime.

    Thread safety
    ─────────────
    All inference runs in asyncio.to_thread() so this class is safe to use
    from async FastAPI routes and LangGraph nodes concurrently.
    """

    def __init__(
        self,
        min_score:  float = RERANKER_MIN_SCORE,
    ) -> None:
        self.min_score          = min_score
        self._cross_encoder     = CrossEncoderBackend()
        self._bi_encoder        = BiEncoderFallbackBackend()
        self._cohere            = CohereRerankBackend()
        self._strategy:  Optional[str]  = None  # resolved on first use
        self._initialized: bool = False
        self._init_lock         = asyncio.Lock()

    # ── Initialisation ────────────────────────────────────────────────────────

    async def init(self) -> None:
        """
        Resolve which backend to use and pre-load it.
        Call once at startup; also called lazily on first rerank().
        """
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return

            if self._cohere.available:
                self._strategy = "cohere"
                log.info("Reranker strategy: Cohere Rerank API")
            else:
                # try to load cross-encoder
                loaded = await self._cross_encoder.load()
                if loaded:
                    self._strategy = "cross_encoder"
                    log.info("Reranker strategy: CrossEncoder (%s)", DEFAULT_CROSS_ENCODER_MODEL)
                else:
                    self._strategy = "bi_encoder"
                    log.info("Reranker strategy: BiEncoder fallback")

            self._initialized = True

    async def _ensure_ready(self) -> None:
        if not self._initialized:
            await self.init()

    # ══════════════════════════════════════════════════════════════════════════
    #  PUBLIC RERANK API
    # ══════════════════════════════════════════════════════════════════════════

    async def rerank(
        self,
        query:      str,
        candidates: list[dict[str, Any]],
        top_k:      int = 5,
        strategy:   Optional[str] = None,
    ) -> list[RerankResult]:
        """
        Re-rank a list of candidate documents for a query.

        Parameters
        ----------
        query       : the user query / clinical question
        candidates  : list of dicts, each containing at least:
                        - "document" or "content"  : str  — document text
                        - "doc_id"                 : str  — unique identifier
                        - "metadata"               : dict — optional metadata
                        - "similarity" or "score"  : float — original score
        top_k       : number of results to return after re-ranking
        strategy    : override the auto-selected strategy
                      ("cross_encoder" | "bi_encoder" | "cohere")

        Returns
        -------
        List of RerankResult objects sorted by rerank_score descending,
        truncated to top_k.  Documents scoring below min_score are filtered.
        """
        await self._ensure_ready()

        if not candidates:
            return []

        t0 = time.monotonic()

        # ── Normalise candidate format ────────────────────────────────────────
        normalised = self._normalise_candidates(candidates)
        documents  = [c["document"] for c in normalised]

        # ── Select strategy ───────────────────────────────────────────────────
        active_strategy = strategy or self._strategy or "bi_encoder"

        # ── Score ─────────────────────────────────────────────────────────────
        try:
            scores = await self._score(query, documents, active_strategy)
        except Exception as exc:
            log.warning("Reranking failed (%s), using original order: %s", active_strategy, exc)
            scores = [c.get("original_score", 0.5) for c in normalised]

        # ── Build RerankResult objects ────────────────────────────────────────
        results: list[RerankResult] = []
        for i, (candidate, score) in enumerate(zip(normalised, scores)):
            if score < self.min_score:
                continue
            results.append(RerankResult(
                doc_id        = candidate.get("doc_id", f"doc_{i}"),
                document      = candidate["document"],
                rerank_score  = round(score, 6),
                original_score = candidate.get("original_score", 0.0),
                original_rank  = i + 1,
                metadata      = candidate.get("metadata", {}),
                strategy      = active_strategy,
            ))

        # ── Sort by rerank score and assign final ranks ───────────────────────
        results.sort(key=lambda r: r.rerank_score, reverse=True)
        for rank, result in enumerate(results, 1):
            result.rerank_rank = rank

        top = results[:top_k]

        # ── Log telemetry ─────────────────────────────────────────────────────
        elapsed_ms = (time.monotonic() - t0) * 1000
        if top:
            stats = RerankStats(
                query       = query,
                n_candidates = len(candidates),
                n_returned  = len(top),
                strategy    = active_strategy,
                latency_ms  = elapsed_ms,
                min_score   = min(r.rerank_score for r in top),
                max_score   = max(r.rerank_score for r in top),
                mean_score  = sum(r.rerank_score for r in top) / len(top),
            )
            log.debug("Reranker: %s", stats.to_dict())

        return top

    async def rerank_from_hybrid(
        self,
        query:      str,
        hybrid_results: list,          # list[HybridResult] from HybridRetriever
        top_k:      int = 5,
    ) -> list[RerankResult]:
        """
        Convenience method for re-ranking HybridResult objects directly.

        Converts HybridResult objects to the candidate dict format,
        re-ranks, and returns RerankResult objects.
        """
        candidates = []
        for hr in hybrid_results:
            candidates.append({
                "doc_id":         hr.doc_id,
                "document":       hr.content,
                "original_score": hr.rrf_score,
                "metadata":       hr.metadata,
            })
        return await self.rerank(query, candidates, top_k)

    async def rerank_multi_query(
        self,
        queries:    list[str],
        candidates: list[dict[str, Any]],
        top_k:      int = 5,
    ) -> list[RerankResult]:
        """
        Re-rank candidates using multiple queries.

        Scores each candidate against all queries, then takes the max score
        across queries for each candidate.  Useful when the query has been
        decomposed into multiple aspects (e.g. symptoms + diagnosis).
        """
        if not queries or not candidates:
            return []

        await self._ensure_ready()

        # Normalise once
        normalised = self._normalise_candidates(candidates)
        documents  = [c["document"] for c in normalised]

        # Score for each query
        all_scores: list[list[float]] = []
        for query in queries:
            try:
                scores = await self._score(query, documents, self._strategy or "bi_encoder")
                all_scores.append(scores)
            except Exception as exc:
                log.warning("Multi-query rerank failed for '%s': %s", query[:40], exc)

        if not all_scores:
            return []

        # Take max score across all queries for each document
        max_scores = [
            max(all_scores[qi][di] for qi in range(len(all_scores)))
            for di in range(len(documents))
        ]

        # Build results
        results: list[RerankResult] = []
        for i, (candidate, score) in enumerate(zip(normalised, max_scores)):
            if score < self.min_score:
                continue
            results.append(RerankResult(
                doc_id        = candidate.get("doc_id", f"doc_{i}"),
                document      = candidate["document"],
                rerank_score  = round(score, 6),
                original_score = candidate.get("original_score", 0.0),
                original_rank  = i + 1,
                metadata      = candidate.get("metadata", {}),
                strategy      = f"multi_query_{self._strategy}",
            ))

        results.sort(key=lambda r: r.rerank_score, reverse=True)
        for rank, result in enumerate(results, 1):
            result.rerank_rank = rank

        return results[:top_k]

    # ══════════════════════════════════════════════════════════════════════════
    #  INTERNAL SCORING DISPATCH
    # ══════════════════════════════════════════════════════════════════════════

    async def _score(
        self,
        query:    str,
        documents: list[str],
        strategy: str,
    ) -> list[float]:
        """Dispatch to the correct scoring backend."""
        if strategy == "cohere" and self._cohere.available:
            return await self._cohere.score(query, documents)

        if strategy == "cross_encoder" and self._cross_encoder.available:
            return await self._cross_encoder.score(query, documents)

        # fallback: bi-encoder
        return await self._bi_encoder.score(query, documents)

    # ══════════════════════════════════════════════════════════════════════════
    #  CANDIDATE NORMALISATION
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _normalise_candidates(
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Normalise candidate dicts to a uniform internal format.

        Handles multiple input formats:
          - {"document": ..., "doc_id": ..., "similarity": ...}  (RAG chunk format)
          - {"content": ..., "doc_id": ..., "rrf_score": ...}    (HybridResult.to_dict)
          - {"text": ..., "id": ..., "score": ...}               (generic format)
        """
        normalised = []
        for i, c in enumerate(candidates):
            doc = (
                c.get("document")
                or c.get("content")
                or c.get("text")
                or c.get("chunk")
                or ""
            )
            doc_id = (
                c.get("doc_id")
                or c.get("id")
                or c.get("chunk_id")
                or f"doc_{i}"
            )
            original_score = float(
                c.get("similarity")
                or c.get("rrf_score")
                or c.get("score")
                or c.get("dense_score")
                or 0.0
            )
            metadata = c.get("metadata") or c.get("meta") or {}

            normalised.append({
                "document":       str(doc).strip(),
                "doc_id":         str(doc_id),
                "original_score": original_score,
                "metadata":       metadata,
            })

        return normalised

    # ══════════════════════════════════════════════════════════════════════════
    #  CONVENIENCE — CONVERT TO RAG CHUNKS
    # ══════════════════════════════════════════════════════════════════════════

    async def rerank_to_rag_chunks(
        self,
        query:      str,
        candidates: list[dict[str, Any]],
        top_k:      int = 5,
    ) -> list[dict[str, Any]]:
        """
        Re-rank and return results in the RAG chunk dict format:
        [{"document": ..., "similarity": ..., "metadata": ..., "doc_id": ...}]

        Compatible with MedicalRAGPipeline and InsuranceRAGPipeline consumers.
        """
        results = await self.rerank(query, candidates, top_k)
        return [r.to_rag_chunk() for r in results]

    # ── Stats ─────────────────────────────────────────────────────────────────

    @property
    def strategy(self) -> Optional[str]:
        return self._strategy

    def __repr__(self) -> str:
        status = "ready" if self._initialized else "uninit"
        return f"<Reranker strategy={self._strategy or 'unknown'} [{status}]>"


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE-LEVEL SINGLETON
# ══════════════════════════════════════════════════════════════════════════════

#: Shared reranker singleton — import and call directly.
#: Strategy is resolved lazily on first rerank() call.
reranker = Reranker()


# ══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

async def rerank_medical(
    query:      str,
    candidates: list[dict[str, Any]],
    top_k:      int = 5,
) -> list[RerankResult]:
    """
    Re-rank candidates from the medical knowledge collection.

    Parameters
    ----------
    query      : clinical query text
    candidates : list of RAG chunk dicts or HybridResult.to_dict() outputs
    top_k      : number of results to return

    Returns
    -------
    List of RerankResult sorted by rerank_score descending.
    """
    return await reranker.rerank(query, candidates, top_k)


async def rerank_insurance(
    query:      str,
    candidates: list[dict[str, Any]],
    top_k:      int = 5,
) -> list[RerankResult]:
    """
    Re-rank candidates from the insurance policy collection.

    Parameters
    ----------
    query      : claim description or policy query
    candidates : list of RAG chunk dicts or PolicyChunk.to_dict() outputs
    top_k      : number of results to return

    Returns
    -------
    List of RerankResult sorted by rerank_score descending.
    """
    return await reranker.rerank(query, candidates, top_k)


async def rerank_and_build_context(
    query:           str,
    candidates:      list[dict[str, Any]],
    top_k:           int = 5,
    max_chars:       int = 4000,
    section_header:  str = "RETRIEVED CONTEXT",
) -> str:
    """
    Re-rank candidates and immediately format the top-k results into
    a prompt-ready context block for LLM injection.

    Parameters
    ----------
    query           : the query being answered
    candidates      : list of candidate dicts
    top_k           : number of documents to include
    max_chars       : maximum total characters for the context block
    section_header  : header label for the context block

    Returns
    -------
    Formatted string ready to inject into an LLM system prompt.
    """
    results = await reranker.rerank(query, candidates, top_k)

    if not results:
        return f"=== {section_header} ===\nNo relevant documents found.\n{'=' * (len(section_header) + 8)}"

    lines = [f"=== {section_header} ==="]
    total_chars = 0

    for i, result in enumerate(results, 1):
        chunk_header = (
            f"\n[{i}] Relevance: {result.rerank_score:.0%}"
        )
        if result.metadata:
            meta_parts = []
            for key in ("category", "clause_type", "condition", "source", "policy_name"):
                val = result.metadata.get(key)
                if val:
                    meta_parts.append(f"{key}={val}")
            if meta_parts:
                chunk_header += f" | {' | '.join(meta_parts)}"

        doc_text = result.document.strip()
        available = max_chars - total_chars - len(chunk_header) - 10
        if available <= 50:
            break
        if len(doc_text) > available:
            doc_text = doc_text[:available] + "…"

        lines.append(chunk_header)
        lines.append(doc_text)
        total_chars += len(chunk_header) + len(doc_text)

    lines.append("=" * (len(section_header) + 8))
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE DEMO
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.rag.reranker

    Tests the cross-encoder and bi-encoder fallback with synthetic candidates.
    """
    import os
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")
    os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    query = "dengue fever platelet count treatment guidelines"

    # Synthetic candidates with varying relevance
    candidates = [
        {
            "doc_id": "dengue_treatment_001",
            "document": (
                "Management of Dengue Fever: Oral hydration, Paracetamol for fever. "
                "AVOID NSAIDs. Monitor platelet count daily. "
                "Platelet < 10,000 or active bleeding → platelet transfusion. "
                "Hospitalize if platelet < 20,000 or any warning sign."
            ),
            "similarity": 0.82,
            "metadata": {"category": "treatment", "condition": "Dengue Fever"},
        },
        {
            "doc_id": "cbc_test_001",
            "document": (
                "Complete Blood Count (CBC): Platelet normal 1.5–4.0 lakh/mcL. "
                "Thrombocytopenia (low platelet) seen in dengue, ITP, sepsis. "
                "Rising hematocrit + falling platelet = dengue warning sign."
            ),
            "similarity": 0.75,
            "metadata": {"category": "test", "condition": "CBC"},
        },
        {
            "doc_id": "htn_treatment_001",
            "document": (
                "Treatment for Hypertension: Lifestyle modification first. "
                "ACE inhibitors (Enalapril), ARBs (Losartan), CCBs (Amlodipine). "
                "Target BP < 140/90 mmHg."
            ),
            "similarity": 0.32,
            "metadata": {"category": "treatment", "condition": "Hypertension"},
        },
        {
            "doc_id": "dengue_disease_001",
            "document": (
                "Dengue Fever: Mosquito-borne viral illness caused by DENV-1 to DENV-4. "
                "ICD-10: A90. High fever 104°F, severe headache, joint and muscle pain. "
                "Warning signs: abdominal pain, bleeding, rapid platelet decline."
            ),
            "similarity": 0.78,
            "metadata": {"category": "disease", "condition": "Dengue Fever"},
        },
        {
            "doc_id": "malaria_treatment_001",
            "document": (
                "Malaria Treatment: Artemisinin Combination Therapy (ACT). "
                "IV Artesunate for severe malaria. Refer to hospital immediately."
            ),
            "similarity": 0.45,
            "metadata": {"category": "treatment", "condition": "Malaria"},
        },
    ]

    print("=" * 60)
    print(f"Query : {query}")
    print(f"Input : {len(candidates)} candidates")
    print("=" * 60)

    # Initialise and print selected strategy
    r = Reranker()
    await r.init()
    print(f"Strategy: {r.strategy}")
    print()

    results = await r.rerank(query, candidates, top_k=4)

    print("Re-ranked results:")
    for res in results:
        print(
            f"  [{res.rerank_rank}] score={res.rerank_score:.4f} "
            f"(was #{res.original_rank}, orig={res.original_score:.3f}) "
            f"| {res.document[:70].strip()}"
        )

    print()
    print("Context block preview:")
    context = await rerank_and_build_context(query, candidates, top_k=3)
    print(context[:800])

    print()
    print("Bi-encoder fallback direct test:")
    be = BiEncoderFallbackBackend()
    be_scores = await be.score(query, [c["document"] for c in candidates[:3]])
    for i, s in enumerate(be_scores):
        print(f"  [{i+1}] bi-encoder score: {s:.4f}")

    print()
    print("CrossEncoder backend status:", CrossEncoderBackend())


if __name__ == "__main__":
    asyncio.run(_demo())

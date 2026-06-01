"""
MediGraph AI — Hybrid Retriever
=================================
Enterprise-grade hybrid retrieval system combining dense vector search
(ChromaDB + BGE embeddings) with sparse BM25 keyword search, then
fusing results via Reciprocal Rank Fusion (RRF).

Architecture
------------
This module provides a unified HybridRetriever class that sits between
the high-level RAG pipeline methods (InsuranceRAGPipeline, MedicalRAGPipeline)
and ChromaDB.  Every retrieval call in both RAG modules can optionally route
through this retriever to get hybrid results instead of pure dense search.

Why hybrid?
-----------
Dense (vector) search excels at semantic similarity — it finds conceptually
related chunks even when exact keywords are absent.  But it can miss results
when the query contains rare clinical terms, drug names, ICD codes, or
insurance clause numbers that are underrepresented in the embedding space.

Sparse (BM25) search is exact-match aware — it ranks documents by term
frequency / inverse document frequency, catching exact keyword hits that
dense search misses.

Hybrid = best of both worlds.

Fusion Strategy — Reciprocal Rank Fusion (RRF)
------------------------------------------------
RRF is a robust, parameter-free rank fusion technique:

    RRF_score(doc) = Σ_k  1 / (k + rank_k(doc))

where k = 60 (empirically optimal default) and rank_k is the rank
assigned by retrieval method k.  The fused score is NOT a raw similarity
value — it is a rank-based score used purely for ordering.

Components
----------
  BM25Index         — in-process BM25 index built from ChromaDB documents
  DenseRetriever    — wraps ChromaDB collection queries (already async)
  HybridRetriever   — orchestrates both, fuses via RRF, returns HybridResult

Supported collections
---------------------
  medical_knowledge    — CAT_DISEASE, CAT_TREATMENT, CAT_DRUG, CAT_TEST …
  insurance_policies   — CLAUSE_COVERAGE, CLAUSE_EXCLUSION, CLAUSE_FRAUD …
  semantic_memory      — patient conversation / diagnosis embeddings

Integration points
------------------
This retriever is called by:

  MedicalRAGPipeline._retrieve()        ← optional hybrid mode
  InsuranceRAGPipeline._retrieve()      ← optional hybrid mode
  MedicalKnowledgeAgent._retrieve()     ← enriched retrieval
  InsurancePolicyRetrievalAgent         ← clause-level precision

Usage
-----
    from backend.rag.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(collection_name="medical_knowledge")
    await retriever.init()

    results = await retriever.retrieve(
        query="dengue fever treatment platelet count",
        n_results=5,
        metadata_filter={"category": "treatment"},
        alpha=0.6,           # 0 = pure BM25, 1 = pure dense, 0.6 = hybrid
    )

    for r in results:
        print(f"[{r.rrf_score:.4f}] {r.content[:120]}")

Config
------
  HYBRID_ALPHA            — default blend weight (env var, default 0.6)
  HYBRID_BM25_K1          — BM25 term saturation (default 1.5)
  HYBRID_BM25_B           — BM25 length normalization (default 0.75)
  HYBRID_RRF_K            — RRF rank constant (default 60)
  HYBRID_MAX_CANDIDATES   — max candidates fetched from each retriever (default 30)
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.hybrid_retriever")

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_ALPHA           = float(os.getenv("HYBRID_ALPHA", "0.6"))
BM25_K1                 = float(os.getenv("HYBRID_BM25_K1", "1.5"))
BM25_B                  = float(os.getenv("HYBRID_BM25_B", "0.75"))
RRF_K                   = int(os.getenv("HYBRID_RRF_K", "60"))
MAX_CANDIDATES          = int(os.getenv("HYBRID_MAX_CANDIDATES", "30"))
MIN_SIMILARITY_DENSE    = 0.15  # discard dense results below this threshold


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class HybridResult:
    """
    A single document returned by the HybridRetriever.

    Carries both the fused RRF score and the individual
    dense/sparse scores for observability.
    """
    doc_id:         str
    content:        str
    rrf_score:      float           # fused score (higher = more relevant)
    dense_score:    float = 0.0     # cosine similarity from ChromaDB (0–1)
    sparse_score:   float = 0.0     # BM25 score (un-normalised)
    dense_rank:     int   = 0       # rank in dense results (1-based)
    sparse_rank:    int   = 0       # rank in BM25 results (1-based)
    metadata:       dict  = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id":       self.doc_id,
            "content":      self.content,
            "rrf_score":    round(self.rrf_score, 6),
            "dense_score":  round(self.dense_score, 4),
            "sparse_score": round(self.sparse_score, 4),
            "dense_rank":   self.dense_rank,
            "sparse_rank":  self.sparse_rank,
            "metadata":     self.metadata,
        }

    def to_rag_chunk(self) -> dict[str, Any]:
        """
        Convert to the dict format expected by MedicalRAGPipeline
        and InsuranceRAGPipeline downstream consumers.
        """
        return {
            "document":   self.content,
            "similarity": self.dense_score if self.dense_score > 0 else self.rrf_score,
            "metadata":   self.metadata,
            "doc_id":     self.doc_id,
        }


@dataclass
class RetrievalStats:
    """Telemetry for a single hybrid retrieval call."""
    query:              str
    collection:         str
    alpha:              float
    dense_count:        int = 0
    sparse_count:       int = 0
    fused_count:        int = 0
    dense_only_count:   int = 0   # docs in dense but not sparse
    sparse_only_count:  int = 0   # docs in sparse but not dense
    overlap_count:      int = 0   # docs in both
    latency_ms:         float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query":            self.query[:60],
            "collection":       self.collection,
            "alpha":            self.alpha,
            "dense_count":      self.dense_count,
            "sparse_count":     self.sparse_count,
            "fused_count":      self.fused_count,
            "overlap_count":    self.overlap_count,
            "latency_ms":       round(self.latency_ms, 1),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  BM25 INDEX
# ══════════════════════════════════════════════════════════════════════════════

class BM25Index:
    """
    In-process BM25 index built from a flat list of document strings.

    BM25 (Best Match 25) is a probabilistic term-weighting ranking function.
    This implementation does not require any external library — it is a
    pure-Python BM25 implementation suitable for the corpus sizes
    encountered in MediGraph AI (hundreds to low thousands of chunks).

    For very large corpora (>50 k documents), consider replacing with
    rank_bm25.BM25Okapi for performance, but the implementation is
    API-compatible.

    BM25 formula
    ------------
    score(D, Q) = Σ_{t∈Q}  IDF(t) ·  (tf(t,D) · (k1+1)) / (tf(t,D) + k1·(1 - b + b·|D|/avgdl))

    where
      tf(t, D)  = term frequency of t in document D
      |D|       = document length in tokens
      avgdl     = average document length across corpus
      k1        = term saturation parameter (default 1.5)
      b         = length normalization parameter (default 0.75)
      IDF(t)    = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
      N         = total number of documents
      df(t)     = number of documents containing term t
    """

    # Medical / clinical stop words (supplement standard English stop words)
    _MEDICAL_STOP_WORDS: frozenset[str] = frozenset({
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "up", "as", "is", "it", "its",
        "this", "that", "are", "was", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should",
        "may", "might", "shall", "can", "not", "no", "nor", "so", "yet",
        "both", "either", "neither", "only", "just", "also", "than",
        "more", "most", "less", "some", "any", "each", "every", "all",
        "per", "via", "if", "when", "while", "after", "before", "during",
        "about", "within", "between", "among", "against", "through",
        "patient", "patients", "medical", "health", "care", "clinical",
    })

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b  = b

        # index state
        self._doc_ids:     list[str]         = []
        self._tokenized:   list[list[str]]   = []
        self._doc_freqs:   list[dict[str, int]] = []   # tf per document
        self._idf:         dict[str, float]  = {}
        self._doc_lengths: list[int]         = []
        self._avg_dl:      float             = 0.0
        self._n_docs:      int               = 0
        self._built:       bool              = False

    # ── Tokenization ──────────────────────────────────────────────────────────

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        """
        Lowercase, strip punctuation, split on whitespace, remove stop words.
        Retains numbers and alphanumeric tokens (important for drug names,
        dosages like '500mg', ICD codes, etc.).
        """
        # lowercase
        text = text.lower()
        # remove punctuation except hyphen (preserves "dengue-fever", "HbA1c")
        text = re.sub(r"[^\w\s\-]", " ", text)
        tokens = text.split()
        # filter stop words and very short tokens (≤ 1 char)
        return [t for t in tokens if t not in cls._MEDICAL_STOP_WORDS and len(t) > 1]

    # ── Index building ────────────────────────────────────────────────────────

    def build(self, doc_ids: list[str], documents: list[str]) -> None:
        """
        Build the BM25 index from a list of document strings.

        Parameters
        ----------
        doc_ids   : unique IDs parallel to documents
        documents : raw text of each document

        This is synchronous and is intended to be called inside
        asyncio.to_thread() from the async interface.
        """
        assert len(doc_ids) == len(documents), "doc_ids and documents must have same length"

        self._doc_ids   = list(doc_ids)
        self._tokenized = [self._tokenize(d) for d in documents]
        self._n_docs    = len(documents)

        # compute term frequencies per document
        self._doc_freqs = []
        self._doc_lengths = []
        corpus_freq: dict[str, int] = defaultdict(int)  # df per term

        for tokens in self._tokenized:
            tf: dict[str, int] = defaultdict(int)
            for token in tokens:
                tf[token] += 1
            self._doc_freqs.append(dict(tf))
            self._doc_lengths.append(len(tokens))
            for term in set(tokens):
                corpus_freq[term] += 1

        total_len = sum(self._doc_lengths)
        self._avg_dl = total_len / max(self._n_docs, 1)

        # compute IDF for each term
        self._idf = {}
        for term, df in corpus_freq.items():
            # Robertson / BM25+ IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)
            self._idf[term] = math.log(
                (self._n_docs - df + 0.5) / (df + 0.5) + 1.0
            )

        self._built = True
        log.debug(
            "BM25 index built | docs=%d | avg_dl=%.1f | vocab=%d",
            self._n_docs, self._avg_dl, len(self._idf),
        )

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score(self, query: str, top_k: int = MAX_CANDIDATES) -> list[tuple[str, float]]:
        """
        Score all documents against the query and return the top-k results.

        Parameters
        ----------
        query  : raw query text (will be tokenized internally)
        top_k  : number of results to return

        Returns
        -------
        list of (doc_id, score) tuples sorted by descending score.
        """
        if not self._built:
            raise RuntimeError("BM25Index.build() must be called before scoring.")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: list[float] = [0.0] * self._n_docs

        for token in query_tokens:
            if token not in self._idf:
                continue  # OOV term — no contribution
            idf = self._idf[token]
            for i, (tf_dict, dl) in enumerate(zip(self._doc_freqs, self._doc_lengths)):
                tf = tf_dict.get(token, 0)
                if tf == 0:
                    continue
                # BM25 term score
                numer = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self._avg_dl, 1))
                scores[i] += idf * (numer / denom)

        # pair with doc_ids and sort
        paired = [(self._doc_ids[i], scores[i]) for i in range(self._n_docs) if scores[i] > 0]
        paired.sort(key=lambda x: x[1], reverse=True)
        return paired[:top_k]

    def __len__(self) -> int:
        return self._n_docs

    def __repr__(self) -> str:
        status = "built" if self._built else "empty"
        return f"<BM25Index [{status}] docs={self._n_docs} vocab={len(self._idf)}>"


# ══════════════════════════════════════════════════════════════════════════════
#  COLLECTION CORPUS CACHE
# ══════════════════════════════════════════════════════════════════════════════

class CollectionCorpusCache:
    """
    Lazy-loading, in-process cache of ChromaDB collection corpora.

    Fetches all documents from a collection once and keeps them in memory
    so the BM25 index can be built without repeated DB queries.

    The corpus is considered stale after CACHE_TTL_SECONDS and will be
    refreshed on the next retrieval call.
    """

    CACHE_TTL_SECONDS = int(os.getenv("HYBRID_CORPUS_CACHE_TTL", "300"))  # 5 minutes

    def __init__(self) -> None:
        # {collection_name: {"ids": [...], "documents": [...], "metadatas": [...], "ts": float}}
        self._store: dict[str, dict] = {}
        self._lock = asyncio.Lock()

    async def get_corpus(
        self,
        collection,     # ChromaDB collection object
        collection_name: str,
    ) -> tuple[list[str], list[str], list[dict]]:
        """
        Return (ids, documents, metadatas) for the collection.
        Fetches from ChromaDB if cache is empty or stale.
        """
        import time

        async with self._lock:
            entry = self._store.get(collection_name)
            if entry and (time.monotonic() - entry["ts"]) < self.CACHE_TTL_SECONDS:
                return entry["ids"], entry["documents"], entry["metadatas"]

        # Cache miss / stale — fetch from ChromaDB
        def _fetch():
            result = collection.get(
                include=["documents", "metadatas"],
                limit=10_000,   # practical upper bound for a single collection
            )
            return (
                result.get("ids", []),
                result.get("documents", []),
                result.get("metadatas", []),
            )

        ids, documents, metadatas = await asyncio.to_thread(_fetch)

        import time
        async with self._lock:
            self._store[collection_name] = {
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
                "ts": time.monotonic(),
            }

        log.debug(
            "CorpusCache: fetched %d docs for collection '%s'",
            len(ids), collection_name,
        )
        return ids, documents, metadatas

    def invalidate(self, collection_name: str) -> None:
        """Force cache expiry for a collection (call after ingestion)."""
        self._store.pop(collection_name, None)

    def stats(self) -> dict[str, int]:
        return {name: len(entry["ids"]) for name, entry in self._store.items()}


# ── Module-level singleton ────────────────────────────────────────────────────
_corpus_cache = CollectionCorpusCache()


# ══════════════════════════════════════════════════════════════════════════════
#  HYBRID RETRIEVER
# ══════════════════════════════════════════════════════════════════════════════

class HybridRetriever:
    """
    Hybrid dense + sparse retriever with Reciprocal Rank Fusion.

    Initialization
    --------------
    HybridRetriever is collection-scoped — one instance per ChromaDB
    collection.  Use HybridRetrieverFactory for multi-collection use cases.

    Retrieval Flow
    --------------
    1. Dense retrieval  → query ChromaDB with BGE embedding (async)
    2. Sparse retrieval → query BM25 index built from cached corpus (sync)
    3. Fuse both result lists via RRF
    4. Return top-n fused results as HybridResult objects

    Alpha parameter
    ---------------
    Alpha controls how much weight to give dense vs sparse in the FINAL
    score computation (used when emitting dense_score / sparse_score
    for observability).  The RRF rank fusion itself is parameter-free;
    alpha only affects the reported component scores.

    When alpha=1.0, the RANK ORDER comes entirely from dense results
    (RRF denominator uses only dense ranks).
    When alpha=0.0, it comes entirely from BM25 ranks.
    When 0 < alpha < 1, both contribute.
    """

    def __init__(
        self,
        collection_name: str,
        alpha: float = DEFAULT_ALPHA,
        rrf_k: int = RRF_K,
        max_candidates: int = MAX_CANDIDATES,
        bm25_k1: float = BM25_K1,
        bm25_b: float = BM25_B,
    ) -> None:
        self.collection_name = collection_name
        self.alpha           = alpha
        self.rrf_k           = rrf_k
        self.max_candidates  = max_candidates

        self._collection     = None
        self._bm25           = BM25Index(k1=bm25_k1, b=bm25_b)
        self._bm25_lock      = asyncio.Lock()
        self._bm25_built     = False
        self._initialised    = False
        self._init_lock      = asyncio.Lock()

    # ── Initialisation ────────────────────────────────────────────────────────

    async def init(self) -> None:
        """
        Load the ChromaDB collection and build the BM25 index from its corpus.
        Call once at startup or lazily on first retrieval.
        """
        if self._initialised:
            return
        async with self._init_lock:
            if not self._initialised:
                await asyncio.to_thread(self._init_collection_sync)
                await self._build_bm25()
                self._initialised = True

    def _init_collection_sync(self) -> None:
        """Synchronous ChromaDB client + collection setup."""
        import chromadb
        from backend.rag.embedding_generator import embedder  # noqa

        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        client = chromadb.PersistentClient(path=persist_dir)
        ef = embedder.as_chromadb_embedding_function()
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        count = self._collection.count()
        log.info(
            "HybridRetriever: collection '%s' loaded | docs=%d",
            self.collection_name, count,
        )

    async def _build_bm25(self) -> None:
        """Fetch corpus from ChromaDB and build the in-process BM25 index."""
        async with self._bm25_lock:
            if self._bm25_built:
                return
            ids, documents, _ = await _corpus_cache.get_corpus(
                self._collection, self.collection_name
            )
            if not documents:
                log.warning(
                    "HybridRetriever: collection '%s' is empty — BM25 will return no results.",
                    self.collection_name,
                )
                self._bm25_built = True
                return
            await asyncio.to_thread(self._bm25.build, ids, documents)
            self._bm25_built = True
            log.info(
                "BM25 index built for '%s' | docs=%d",
                self.collection_name, len(self._bm25),
            )

    async def refresh(self) -> None:
        """
        Invalidate corpus cache and rebuild the BM25 index.
        Call after new documents are ingested into the collection.
        """
        _corpus_cache.invalidate(self.collection_name)
        async with self._bm25_lock:
            self._bm25_built = False
        await self._build_bm25()
        log.info("HybridRetriever: refreshed index for '%s'", self.collection_name)

    async def _ensure_ready(self) -> None:
        if not self._initialised:
            await self.init()

    # ══════════════════════════════════════════════════════════════════════════
    #  DENSE RETRIEVAL
    # ══════════════════════════════════════════════════════════════════════════

    async def _dense_retrieve(
        self,
        query: str,
        n_results: int,
        metadata_filter: Optional[dict] = None,
    ) -> list[tuple[str, float, dict]]:
        """
        Query ChromaDB and return (doc_id, cosine_similarity, metadata) tuples.
        Filters out results below MIN_SIMILARITY_DENSE.
        """
        await self._ensure_ready()

        def _query():
            kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": min(n_results, 50),
                "include": ["documents", "metadatas", "distances"],
            }
            if metadata_filter:
                kwargs["where"] = metadata_filter
            return self._collection.query(**kwargs)

        try:
            result = await asyncio.to_thread(_query)
        except Exception as exc:
            log.warning("Dense retrieval failed for '%s': %s", self.collection_name, exc)
            # retry without filter on exception (ChromaDB raises if no docs match filter)
            try:
                result = await asyncio.to_thread(lambda: self._collection.query(
                    query_texts=[query],
                    n_results=min(n_results, 50),
                    include=["documents", "metadatas", "distances"],
                ))
            except Exception as exc2:
                log.error("Dense retrieval fallback also failed: %s", exc2)
                return []

        ids       = result.get("ids", [[]])[0]
        docs      = result.get("documents", [[]])[0]
        metas     = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        results: list[tuple[str, float, dict]] = []
        for i in range(len(ids)):
            sim = round(1.0 - distances[i], 4)
            if sim < MIN_SIMILARITY_DENSE:
                continue
            meta = metas[i] if i < len(metas) else {}
            results.append((ids[i], sim, meta))

        return results

    # ══════════════════════════════════════════════════════════════════════════
    #  SPARSE RETRIEVAL  (BM25)
    # ══════════════════════════════════════════════════════════════════════════

    async def _sparse_retrieve(
        self,
        query: str,
        n_results: int,
        metadata_filter: Optional[dict] = None,
    ) -> list[tuple[str, float]]:
        """
        Score the corpus with BM25 and return (doc_id, bm25_score) tuples.

        If metadata_filter is provided, we apply it as a post-filter by
        looking up each candidate in the corpus cache.
        """
        await self._ensure_ready()

        # BM25 scoring is synchronous (CPU-bound)
        scored = await asyncio.to_thread(
            self._bm25.score, query, n_results * 3   # over-fetch to allow filter
        )

        if not metadata_filter:
            return scored[:n_results]

        # Post-filter by metadata
        _, _, metadatas_all = await _corpus_cache.get_corpus(
            self._collection, self.collection_name
        )

        # build a quick doc_id → metadata lookup
        ids_all, _, _ = await _corpus_cache.get_corpus(
            self._collection, self.collection_name
        )
        meta_lookup: dict[str, dict] = dict(zip(ids_all, metadatas_all))

        filtered: list[tuple[str, float]] = []
        for doc_id, score in scored:
            meta = meta_lookup.get(doc_id, {})
            if self._matches_filter(meta, metadata_filter):
                filtered.append((doc_id, score))
            if len(filtered) >= n_results:
                break

        return filtered

    @staticmethod
    def _matches_filter(metadata: dict, filter_spec: dict) -> bool:
        """
        Check whether a metadata dict matches a ChromaDB-style where filter.

        Supports:
          {"key": "value"}                       — simple equality
          {"key": {"$in": ["v1", "v2"]}}         — IN list
          {"key": {"$eq": "value"}}              — equality
          {"$and": [{...}, {...}]}               — logical AND
        """
        for key, condition in filter_spec.items():
            if key == "$and":
                if not all(HybridRetriever._matches_filter(metadata, sub) for sub in condition):
                    return False
            elif isinstance(condition, dict):
                val = metadata.get(key)
                if "$eq" in condition and val != condition["$eq"]:
                    return False
                if "$in" in condition and val not in condition["$in"]:
                    return False
                if "$ne" in condition and val == condition["$ne"]:
                    return False
            else:
                if metadata.get(key) != condition:
                    return False
        return True

    # ══════════════════════════════════════════════════════════════════════════
    #  RECIPROCAL RANK FUSION
    # ══════════════════════════════════════════════════════════════════════════

    def _rrf_fuse(
        self,
        dense_results:  list[tuple[str, float]],   # (doc_id, similarity)
        sparse_results: list[tuple[str, float]],   # (doc_id, bm25_score)
        alpha: float,
    ) -> list[tuple[str, float, float, float, int, int]]:
        """
        Fuse dense and sparse ranked lists using Reciprocal Rank Fusion.

        Returns a list of tuples:
            (doc_id, rrf_score, dense_score, sparse_score, dense_rank, sparse_rank)
        sorted by rrf_score descending.
        """
        # Build rank maps (1-based)
        dense_rank_map:  dict[str, int]   = {doc_id: i + 1 for i, (doc_id, _) in enumerate(dense_results)}
        sparse_rank_map: dict[str, int]   = {doc_id: i + 1 for i, (doc_id, _) in enumerate(sparse_results)}
        dense_score_map: dict[str, float] = {doc_id: score for doc_id, score in dense_results}
        sparse_score_map:dict[str, float] = {doc_id: score for doc_id, score in sparse_results}

        # Union of all doc_ids
        all_ids = set(dense_rank_map) | set(sparse_rank_map)

        # Compute RRF score for each document
        # RRF(d) = alpha · 1/(k + rank_dense(d)) + (1-alpha) · 1/(k + rank_sparse(d))
        # When a doc is missing from one list, we use (max_rank + 1) as a penalty rank.
        max_dense_rank  = len(dense_results)  + 1
        max_sparse_rank = len(sparse_results) + 1

        fused: list[tuple[str, float, float, float, int, int]] = []

        for doc_id in all_ids:
            dr = dense_rank_map.get(doc_id, max_dense_rank)
            sr = sparse_rank_map.get(doc_id, max_sparse_rank)

            rrf_dense  = 1.0 / (self.rrf_k + dr)
            rrf_sparse = 1.0 / (self.rrf_k + sr)

            rrf_score = alpha * rrf_dense + (1 - alpha) * rrf_sparse

            fused.append((
                doc_id,
                rrf_score,
                dense_score_map.get(doc_id, 0.0),
                sparse_score_map.get(doc_id, 0.0),
                dr if doc_id in dense_rank_map else 0,
                sr if doc_id in sparse_rank_map else 0,
            ))

        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    # ══════════════════════════════════════════════════════════════════════════
    #  PUBLIC RETRIEVE API
    # ══════════════════════════════════════════════════════════════════════════

    async def retrieve(
        self,
        query:           str,
        n_results:       int                = 5,
        metadata_filter: Optional[dict]     = None,
        alpha:           Optional[float]    = None,
    ) -> list[HybridResult]:
        """
        Run hybrid dense + sparse retrieval and return fused results.

        Parameters
        ----------
        query           : natural-language query text
        n_results       : number of results to return after fusion
        metadata_filter : ChromaDB-style where clause for metadata filtering
        alpha           : blend weight (overrides self.alpha if provided)
                          0.0 = pure BM25, 1.0 = pure dense, 0.6 = default hybrid

        Returns
        -------
        List of HybridResult objects sorted by fused RRF score descending.
        """
        import time
        t0    = time.monotonic()
        blend = alpha if alpha is not None else self.alpha
        cands = min(self.max_candidates, max(n_results * 3, 15))

        # ── Run both retrievers concurrently ──────────────────────────────────
        dense_task  = asyncio.create_task(
            self._dense_retrieve(query, cands, metadata_filter)
        )
        sparse_task = asyncio.create_task(
            self._sparse_retrieve(query, cands, metadata_filter)
        )

        dense_raw, sparse_raw = await asyncio.gather(
            dense_task, sparse_task, return_exceptions=True
        )

        if isinstance(dense_raw, Exception):
            log.warning("Dense retrieval error: %s", dense_raw)
            dense_raw = []
        if isinstance(sparse_raw, Exception):
            log.warning("Sparse retrieval error: %s", sparse_raw)
            sparse_raw = []

        # ── Convert dense to (doc_id, similarity) pairs ───────────────────────
        dense_pairs:  list[tuple[str, float]] = [(r[0], r[1]) for r in dense_raw]
        sparse_pairs: list[tuple[str, float]] = list(sparse_raw)

        # ── Fuse via RRF ──────────────────────────────────────────────────────
        if not dense_pairs and not sparse_pairs:
            return []

        fused = self._rrf_fuse(dense_pairs, sparse_pairs, blend)

        # ── Build content lookup from corpus cache ────────────────────────────
        ids_all, docs_all, metas_all = await _corpus_cache.get_corpus(
            self._collection, self.collection_name
        )
        content_map:  dict[str, str]  = dict(zip(ids_all, docs_all))
        meta_map:     dict[str, dict] = dict(zip(ids_all, metas_all))

        # ── Also incorporate metadata from dense results ───────────────────────
        dense_meta_map: dict[str, dict] = {r[0]: r[2] for r in dense_raw}

        # ── Build HybridResult objects ────────────────────────────────────────
        results: list[HybridResult] = []
        for doc_id, rrf_score, dense_score, sparse_score, dr, sr in fused:
            content = content_map.get(doc_id, "")
            if not content:
                continue  # skip orphaned IDs
            meta = dense_meta_map.get(doc_id) or meta_map.get(doc_id, {})
            results.append(HybridResult(
                doc_id       = doc_id,
                content      = content,
                rrf_score    = rrf_score,
                dense_score  = dense_score,
                sparse_score = sparse_score,
                dense_rank   = dr,
                sparse_rank  = sr,
                metadata     = meta,
            ))
            if len(results) >= n_results:
                break

        elapsed_ms = (time.monotonic() - t0) * 1000

        # ── Log telemetry ─────────────────────────────────────────────────────
        stats = RetrievalStats(
            query        = query,
            collection   = self.collection_name,
            alpha        = blend,
            dense_count  = len(dense_pairs),
            sparse_count = len(sparse_pairs),
            fused_count  = len(results),
            overlap_count = len(
                set(d[0] for d in dense_pairs) & set(s[0] for s in sparse_pairs)
            ),
            latency_ms   = elapsed_ms,
        )
        log.debug("HybridRetriever stats: %s", stats.to_dict())

        return results

    async def retrieve_multi(
        self,
        queries:         list[str],
        n_each:          int                = 4,
        metadata_filter: Optional[dict]     = None,
        alpha:           Optional[float]    = None,
    ) -> list[HybridResult]:
        """
        Run hybrid retrieval for multiple queries concurrently, then
        merge + deduplicate by doc_id (keeping highest RRF score).

        Useful for the multi-query patterns in MedicalRAGPipeline and
        InsuranceRAGPipeline where several aspect queries are fired in parallel.
        """
        tasks = [
            self.retrieve(q, n_results=n_each, metadata_filter=metadata_filter, alpha=alpha)
            for q in queries
        ]
        batches = await asyncio.gather(*tasks, return_exceptions=True)

        seen: dict[str, HybridResult] = {}
        for batch in batches:
            if isinstance(batch, Exception):
                log.warning("Multi-retrieve batch error: %s", batch)
                continue
            for result in batch:
                existing = seen.get(result.doc_id)
                if existing is None or result.rrf_score > existing.rrf_score:
                    seen[result.doc_id] = result

        merged = sorted(seen.values(), key=lambda r: r.rrf_score, reverse=True)
        return merged

    # ── Convenience conversions ───────────────────────────────────────────────

    async def retrieve_as_rag_chunks(
        self,
        query:           str,
        n_results:       int                = 5,
        metadata_filter: Optional[dict]     = None,
        alpha:           Optional[float]    = None,
    ) -> list[dict[str, Any]]:
        """
        Return results in the dict format expected by MedicalRAGPipeline
        and InsuranceRAGPipeline consumers (document, similarity, metadata).
        """
        results = await self.retrieve(query, n_results, metadata_filter, alpha)
        return [r.to_rag_chunk() for r in results]

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def count(self) -> int:
        """Return the number of documents in the collection."""
        await self._ensure_ready()
        def _c():
            return self._collection.count()
        return await asyncio.to_thread(_c)

    def __repr__(self) -> str:
        status = "ready" if self._initialised else "uninitialized"
        return (
            f"<HybridRetriever collection='{self.collection_name}' "
            f"alpha={self.alpha} [{status}] bm25_docs={len(self._bm25)}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  HYBRID RETRIEVER FACTORY
# ══════════════════════════════════════════════════════════════════════════════

class HybridRetrieverFactory:
    """
    Process-wide registry and factory for HybridRetriever instances.

    Ensures one retriever per collection — avoids building multiple
    BM25 indexes for the same collection within the same process.

    Usage
    -----
        from backend.rag.hybrid_retriever import retriever_factory

        # get or create a retriever for the medical knowledge collection
        retriever = await retriever_factory.get("medical_knowledge")

        results = await retriever.retrieve(
            query="dengue fever platelet treatment",
            n_results=5,
            metadata_filter={"category": "treatment"},
        )
    """

    def __init__(self) -> None:
        self._retrievers: dict[str, HybridRetriever] = {}
        self._lock = asyncio.Lock()

    async def get(
        self,
        collection_name: str,
        alpha:           float = DEFAULT_ALPHA,
        rrf_k:           int   = RRF_K,
        max_candidates:  int   = MAX_CANDIDATES,
    ) -> HybridRetriever:
        """
        Return an initialized HybridRetriever for the collection.
        Creates and initializes one if it doesn't exist yet.
        """
        async with self._lock:
            if collection_name not in self._retrievers:
                retriever = HybridRetriever(
                    collection_name = collection_name,
                    alpha           = alpha,
                    rrf_k           = rrf_k,
                    max_candidates  = max_candidates,
                )
                self._retrievers[collection_name] = retriever

        retriever = self._retrievers[collection_name]
        await retriever.init()
        return retriever

    async def refresh_all(self) -> None:
        """Rebuild all BM25 indexes (call after bulk ingestion)."""
        tasks = [r.refresh() for r in self._retrievers.values()]
        await asyncio.gather(*tasks, return_exceptions=True)

    def active_collections(self) -> list[str]:
        return list(self._retrievers.keys())

    def __repr__(self) -> str:
        return f"<HybridRetrieverFactory collections={self.active_collections()}>"


# ── Module-level singleton factory ────────────────────────────────────────────
retriever_factory = HybridRetrieverFactory()


# ══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

async def hybrid_retrieve_medical(
    query:           str,
    n_results:       int                = 5,
    category:        Optional[str]      = None,
    alpha:           float              = DEFAULT_ALPHA,
) -> list[HybridResult]:
    """
    Convenience function for hybrid retrieval from the medical_knowledge collection.

    Parameters
    ----------
    query     : clinical query text
    n_results : number of results
    category  : filter by category (disease | treatment | drug | test | symptom)
    alpha     : blend weight (0 = BM25 only, 1 = dense only, 0.6 = hybrid default)
    """
    retriever = await retriever_factory.get("medical_knowledge")
    meta_filter = {"category": category} if category else None
    return await retriever.retrieve(query, n_results, meta_filter, alpha)


async def hybrid_retrieve_insurance(
    query:        str,
    n_results:    int             = 5,
    clause_type:  Optional[str]  = None,
    claim_type:   Optional[str]  = None,
    alpha:        float          = DEFAULT_ALPHA,
) -> list[HybridResult]:
    """
    Convenience function for hybrid retrieval from the insurance_policies collection.

    Parameters
    ----------
    query       : claim description or policy query text
    n_results   : number of results
    clause_type : filter by clause type (coverage | exclusion | reimbursement | fraud …)
    claim_type  : filter by claim type (Hospitalization | Pharmacy | Surgery …)
    alpha       : blend weight
    """
    retriever = await retriever_factory.get("insurance_policies")

    meta_filter: Optional[dict] = None
    if clause_type and claim_type:
        meta_filter = {
            "$and": [
                {"clause_type": clause_type},
                {"claim_type": {"$in": [claim_type, "General", "All"]}},
            ]
        }
    elif clause_type:
        meta_filter = {"clause_type": clause_type}
    elif claim_type:
        meta_filter = {"claim_type": {"$in": [claim_type, "General", "All"]}}

    return await retriever.retrieve(query, n_results, meta_filter, alpha)


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE DEMO
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.rag.hybrid_retriever

    Requires ChromaDB to be seeded with medical_knowledge data first.
    """
    import os
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")
    os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    print("=== BM25 Index Unit Test ===")
    bm25 = BM25Index()
    docs = [
        "Paracetamol 500mg for fever and pain — safe in pregnancy",
        "Dengue fever treatment: avoid NSAIDs, use Paracetamol",
        "Warfarin anticoagulant — monitor INR, avoid NSAIDs",
        "Metformin for Type 2 Diabetes — first-line oral antidiabetic",
        "Hypertension management with ACE inhibitors and ARBs",
    ]
    ids = [f"doc_{i}" for i in range(len(docs))]
    bm25.build(ids, docs)
    scores = bm25.score("paracetamol fever treatment", top_k=3)
    print(f"BM25 top-3 for 'paracetamol fever treatment':")
    for doc_id, score in scores:
        print(f"  [{score:.4f}] {doc_id}: {docs[ids.index(doc_id)][:60]}")

    print("\n=== Hybrid Retriever Demo ===")
    print("Connecting to ChromaDB medical_knowledge collection...")

    try:
        retriever = await retriever_factory.get("medical_knowledge")
        print(f"Retriever ready: {retriever}")
        count = await retriever.count()
        print(f"Collection has {count} documents\n")

        if count == 0:
            print("Collection is empty — seed it first using MedicalRAGPipeline.seed_knowledge_base()")
            return

        test_queries = [
            ("dengue fever platelet treatment", None, 0.6),
            ("diabetes metformin type 2 blood sugar", "treatment", 0.5),
            ("cbc blood test hemoglobin reference range", "test", 0.7),
        ]

        for query, category, alpha in test_queries:
            results = await hybrid_retrieve_medical(
                query=query,
                n_results=3,
                category=category,
                alpha=alpha,
            )
            print(f"Query : '{query}' [alpha={alpha}, category={category}]")
            print(f"Results: {len(results)}")
            for r in results:
                print(
                    f"  [{r.rrf_score:.5f}] "
                    f"dense={r.dense_score:.3f} sparse={r.sparse_score:.3f} "
                    f"| {r.content[:80].strip()}"
                )
            print()

    except Exception as exc:
        print(f"Demo error (likely ChromaDB not seeded): {exc}")


if __name__ == "__main__":
    asyncio.run(_demo())

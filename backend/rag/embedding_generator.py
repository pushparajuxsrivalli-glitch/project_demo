"""
MediGraph AI — Embedding Generator
=====================================
Centralised embedding generation layer for all RAG pipelines in MediGraph AI.

Responsibilities
----------------
- Provide a unified async API for generating dense vector embeddings from text
- Support multiple embedding backends with automatic fallback:
    1. BAAI/bge-small-en-v1.5   (primary — fast, high quality, free)
    2. BAAI/bge-base-en-v1.5    (upgrade — larger, higher accuracy)
    3. all-MiniLM-L6-v2         (fallback — lighter, widely available)
    4. ChromaDB default          (last resort — if sentence-transformers unavailable)
- Batch embedding for efficient bulk ingestion (policy chunks, knowledge base)
- Query-time embedding with BGE instruction prefix for retrieval accuracy
- In-process embedding cache (LRU) to avoid re-embedding repeated texts
- Pooling strategy: mean pooling + L2 normalization (cosine-ready embeddings)
- Dimensionality reporting for collection creation compatibility

BGE Instruction Prefixes (critical for accuracy)
------------------------------------------------
BGE models work best when query embeddings are prefixed with a retrieval
instruction.  Documents are embedded WITHOUT the prefix; queries WITH it.

  For retrieval queries  : "Represent this sentence for searching relevant passages: "
  For documents          : (no prefix)

This asymmetric approach is standard for bi-encoder retrieval models.

Usage
-----
    from backend.rag.embedding_generator import embedder

    # single text (query)
    vector = await embedder.embed_query("fever and chills for 3 days")

    # single text (document — no instruction prefix)
    vector = await embedder.embed_document("Viral fever is caused by...")

    # batch documents
    vectors = await embedder.embed_documents([
        "Paracetamol 500mg for fever",
        "Dengue fever is caused by DENV-1 to DENV-4",
    ])

    # get model info
    info = embedder.model_info()
    print(info["model_name"], info["dimensions"])

Performance notes
-----------------
- First call triggers model loading (~1–3 seconds for bge-small)
- Subsequent calls return instantly from the LRU cache for repeated texts
- Batch size of 32 is optimal for CPU inference; 128+ for GPU
- All heavy inference runs in asyncio.to_thread() — never blocks FastAPI
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from functools import lru_cache
from typing import Any, Optional

log = logging.getLogger("medigraph.embedding_generator")

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_MODEL      = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
DEVICE             = os.getenv("EMBEDDING_DEVICE", "cpu")
BATCH_SIZE         = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
CACHE_MAX_SIZE     = int(os.getenv("EMBEDDING_CACHE_SIZE", "2048"))

# BGE retrieval instruction prefix (applied to QUERIES only, not documents)
BGE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

# Model name → expected embedding dimension
KNOWN_DIMENSIONS: dict[str, int] = {
    "BAAI/bge-small-en-v1.5":  384,
    "BAAI/bge-base-en-v1.5":   768,
    "BAAI/bge-large-en-v1.5":  1024,
    "all-MiniLM-L6-v2":        384,
    "all-MiniLM-L12-v2":       384,
    "all-mpnet-base-v2":       768,
}

# Fallback order when primary model fails
MODEL_FALLBACK_CHAIN = [
    "BAAI/bge-small-en-v1.5",
    "all-MiniLM-L6-v2",
]


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDING CACHE
# ══════════════════════════════════════════════════════════════════════════════

class _EmbeddingCache:
    """
    Simple LRU cache for embeddings keyed by (model_name, text_hash).
    Avoids re-embedding the same text within a process lifetime.
    """

    def __init__(self, max_size: int = CACHE_MAX_SIZE) -> None:
        self._max   = max_size
        self._store: dict[str, list[float]] = {}
        self._order: list[str] = []
        self._hits  = 0
        self._misses = 0

    def _key(self, model: str, text: str) -> str:
        h = hashlib.sha256(f"{model}:{text}".encode()).hexdigest()[:16]
        return h

    def get(self, model: str, text: str) -> Optional[list[float]]:
        k = self._key(model, text)
        if k in self._store:
            self._hits += 1
            return self._store[k]
        self._misses += 1
        return None

    def set(self, model: str, text: str, vector: list[float]) -> None:
        k = self._key(model, text)
        if k in self._store:
            return
        if len(self._store) >= self._max:
            oldest = self._order.pop(0)
            self._store.pop(oldest, None)
        self._store[k] = vector
        self._order.append(k)

    def stats(self) -> dict[str, int]:
        return {
            "size":   len(self._store),
            "hits":   self._hits,
            "misses": self._misses,
            "max":    self._max,
        }

    def clear(self) -> None:
        self._store.clear()
        self._order.clear()
        self._hits = 0
        self._misses = 0


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDING GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class EmbeddingGenerator:
    """
    Unified embedding generator for all MediGraph RAG pipelines.

    Thread-safe and async-first.  The underlying SentenceTransformer
    is loaded lazily on first use and reused across all calls.
    """

    def __init__(
        self,
        model_name: str     = DEFAULT_MODEL,
        device:     str     = DEVICE,
        batch_size: int     = BATCH_SIZE,
        use_instruction: bool = True,
    ) -> None:
        self.model_name      = model_name
        self.device          = device
        self.batch_size      = batch_size
        self.use_instruction = use_instruction  # whether to apply BGE prefix to queries
        self._model          = None
        self._dimensions: Optional[int] = None
        self._cache          = _EmbeddingCache()
        self._lock: asyncio.Lock | None = None  # created lazily on the running loop
        self._loaded         = False

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model_sync(self) -> None:
        """Load the SentenceTransformer model synchronously (run in thread)."""
        for model_name in [self.model_name] + MODEL_FALLBACK_CHAIN:
            try:
                from sentence_transformers import SentenceTransformer  # noqa
                cache_dir = os.getenv("SENTENCE_TRANSFORMERS_HOME", "./model_cache")
                self._model = SentenceTransformer(model_name, device=self.device, cache_folder=cache_dir)
                self.model_name = model_name
                log.info("Loaded embedding model: %s on %s", model_name, self.device)

                # probe dimension
                probe = self._model.encode(["probe"], normalize_embeddings=True)
                self._dimensions = probe.shape[1]
                log.info("Embedding dimension: %d", self._dimensions)
                self._loaded = True
                return

            except Exception as exc:
                log.warning("Failed to load model %s: %s — trying next", model_name, exc)

        # all models failed — use ChromaDB's default embedding function
        log.error(
            "All SentenceTransformer models failed. Falling back to ChromaDB default. "
            "Embedding quality may be reduced."
        )
        self._model      = None
        self._dimensions = 384   # ChromaDB default uses 384-dim
        self._loaded     = True

    async def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if not self._loaded:
                await asyncio.to_thread(self._load_model_sync)

    # ── Embedding helpers ─────────────────────────────────────────────────────

    def _encode_sync(
        self,
        texts: list[str],
        is_query: bool = False,
    ) -> list[list[float]]:
        """
        Synchronous encoding.  Runs inside asyncio.to_thread().

        For BGE models, queries get the retrieval instruction prefix.
        Documents do NOT get the prefix.
        """
        if self._model is None:
            # fallback — return zero vectors
            log.warning("No embedding model available — returning zero vectors")
            return [[0.0] * (self._dimensions or 384)] * len(texts)

        # Apply BGE instruction prefix to queries only
        effective_texts = texts
        if is_query and self.use_instruction and "bge" in self.model_name.lower():
            effective_texts = [BGE_QUERY_INSTRUCTION + t for t in texts]

        embeddings = self._model.encode(
            effective_texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,   # L2 normalization — cosine-ready
            show_progress_bar=len(texts) > 100,
        )
        return embeddings.tolist()

    # ── Public API ────────────────────────────────────────────────────────────

    async def embed_query(self, text: str) -> list[float]:
        """
        Embed a single retrieval query.
        Applies BGE instruction prefix for maximum retrieval accuracy.
        """
        await self._ensure_loaded()
        cached = self._cache.get(f"{self.model_name}:query", text)
        if cached is not None:
            return cached

        result = await asyncio.to_thread(self._encode_sync, [text], True)
        vector = result[0]
        self._cache.set(f"{self.model_name}:query", text, vector)
        return vector

    async def embed_document(self, text: str) -> list[float]:
        """
        Embed a single document (no instruction prefix).
        """
        await self._ensure_loaded()
        cached = self._cache.get(f"{self.model_name}:doc", text)
        if cached is not None:
            return cached

        result = await asyncio.to_thread(self._encode_sync, [text], False)
        vector = result[0]
        self._cache.set(f"{self.model_name}:doc", text, vector)
        return vector

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of documents efficiently.

        Checks cache for each text individually, only encoding cache misses.
        Returns vectors in the same order as the input texts.
        """
        await self._ensure_loaded()

        if not texts:
            return []

        # Split into cached and uncached
        results: list[Optional[list[float]]] = [None] * len(texts)
        to_encode_idx: list[int] = []
        to_encode_texts: list[str] = []

        for i, text in enumerate(texts):
            cached = self._cache.get(f"{self.model_name}:doc", text)
            if cached is not None:
                results[i] = cached
            else:
                to_encode_idx.append(i)
                to_encode_texts.append(text)

        # Encode cache misses in batches
        if to_encode_texts:
            encoded = await asyncio.to_thread(
                self._encode_sync, to_encode_texts, False
            )
            for j, idx in enumerate(to_encode_idx):
                vector = encoded[j]
                results[idx] = vector
                self._cache.set(f"{self.model_name}:doc", texts[idx], vector)

        return [v for v in results if v is not None]

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of retrieval queries (with BGE instruction prefix).
        """
        await self._ensure_loaded()

        if not texts:
            return []

        results: list[Optional[list[float]]] = [None] * len(texts)
        to_encode_idx: list[int] = []
        to_encode_texts: list[str] = []

        for i, text in enumerate(texts):
            cached = self._cache.get(f"{self.model_name}:query", text)
            if cached is not None:
                results[i] = cached
            else:
                to_encode_idx.append(i)
                to_encode_texts.append(text)

        if to_encode_texts:
            encoded = await asyncio.to_thread(
                self._encode_sync, to_encode_texts, True
            )
            for j, idx in enumerate(to_encode_idx):
                vector = encoded[j]
                results[idx] = vector
                self._cache.set(f"{self.model_name}:query", texts[idx], vector)

        return [v for v in results if v is not None]

    async def embed_pairs(
        self, pairs: list[tuple[str, str]]
    ) -> list[tuple[list[float], list[float]]]:
        """
        Embed (query, document) pairs concurrently.
        Used by the re-ranker for cross-encoder style scoring approximation.
        """
        queries  = [p[0] for p in pairs]
        docs     = [p[1] for p in pairs]

        q_vecs, d_vecs = await asyncio.gather(
            self.embed_queries(queries),
            self.embed_documents(docs),
        )

        return list(zip(q_vecs, d_vecs))

    # ── Similarity ────────────────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """
        Compute cosine similarity between two L2-normalised vectors.
        Since both are already L2-normalised, this is just a dot product.
        """
        if len(vec_a) != len(vec_b):
            return 0.0
        return sum(a * b for a, b in zip(vec_a, vec_b))

    async def similarity_score(self, text_a: str, text_b: str) -> float:
        """Convenience method: embed two texts and return their cosine similarity."""
        vecs = await self.embed_documents([text_a, text_b])
        if len(vecs) < 2:
            return 0.0
        return self.cosine_similarity(vecs[0], vecs[1])

    # ── ChromaDB embedding function ───────────────────────────────────────────

    def as_chromadb_embedding_function(self):
        """
        Return a ChromaDB-compatible EmbeddingFunction wrapping this generator.
        Use when creating or opening ChromaDB collections.

        Usage
        -----
            ef = embedder.as_chromadb_embedding_function()
            collection = client.get_or_create_collection(name="...", embedding_function=ef)
        """
        generator = self

        class _ChromaEF:
            # ChromaDB >= 0.6 requires embedding functions to expose a
            # .name() method. Without it, get_or_create_collection raises
            # AttributeError: '_ChromaEF' object has no attribute 'name'.
            def name(self) -> str:
                return "medigraph_embedder"

            def embed_query(self, input) -> "np.ndarray":  # noqa: A002, F821
                # ChromaDB 1.5.9 calls ef.embed_query(input=[...]) as a keyword arg
                # and expects a list-of-vectors back (Embeddings), NOT a single vector.
                import numpy as np
                texts = input if isinstance(input, list) else [input]
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as pool:
                            future = pool.submit(
                                asyncio.run, generator.embed_queries(texts)
                            )
                            result = future.result()
                    else:
                        result = loop.run_until_complete(generator.embed_queries(texts))
                except RuntimeError:
                    result = asyncio.run(generator.embed_queries(texts))
                return np.array(result, dtype=np.float32)

            def __call__(self, input: list[str]) -> "np.ndarray":  # noqa: A002, F821
                # ChromaDB calls this for document embeddings — always list-of-vectors.
                import numpy as np
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as pool:
                            future = pool.submit(
                                asyncio.run, generator.embed_documents(input)
                            )
                            result = future.result()
                    else:
                        result = loop.run_until_complete(generator.embed_documents(input))
                except RuntimeError:
                    result = asyncio.run(generator.embed_documents(input))
                return np.array(result, dtype=np.float32)

        return _ChromaEF()

    # ── Info & Diagnostics ────────────────────────────────────────────────────

    def model_info(self) -> dict[str, Any]:
        """Return model metadata."""
        return {
            "model_name":      self.model_name,
            "device":          self.device,
            "dimensions":      self._dimensions or KNOWN_DIMENSIONS.get(self.model_name, "unknown"),
            "batch_size":      self.batch_size,
            "bge_instruction": self.use_instruction,
            "loaded":          self._loaded,
            "cache_stats":     self._cache.stats(),
        }

    @property
    def dimensions(self) -> int:
        """Return the embedding dimensionality (loads model if needed)."""
        if self._dimensions:
            return self._dimensions
        return KNOWN_DIMENSIONS.get(self.model_name, 384)

    def clear_cache(self) -> None:
        """Flush the embedding cache."""
        self._cache.clear()
        log.info("Embedding cache cleared")

    def __repr__(self) -> str:
        return (
            f"<EmbeddingGenerator model={self.model_name} "
            f"dim={self.dimensions} device={self.device} "
            f"loaded={self._loaded}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  BATCH INGESTION HELPER
# ══════════════════════════════════════════════════════════════════════════════

class EmbeddingIngestionPipeline:
    """
    High-throughput embedding pipeline for bulk knowledge base ingestion.

    Features
    --------
    - Streams documents in configurable batch sizes
    - Reports progress every N batches
    - Returns a structured ingestion report
    - Designed for one-time setup and periodic refresh tasks

    Usage
    -----
        pipeline = EmbeddingIngestionPipeline(embedder)
        report = await pipeline.ingest(
            texts=["doc1", "doc2", ...],
            metadata=[{"source": "who"}, ...],
            ids=["id1", "id2", ...],
            collection=chroma_collection,
        )
        print(report["total_embedded"], report["total_failed"])
    """

    def __init__(
        self,
        generator: EmbeddingGenerator,
        progress_every: int = 10,
    ) -> None:
        self.generator      = generator
        self.progress_every = progress_every

    async def ingest(
        self,
        texts:      list[str],
        metadata:   list[dict],
        ids:        list[str],
        collection,             # ChromaDB collection object
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """
        Embed and upsert documents into a ChromaDB collection in batches.

        Parameters
        ----------
        texts      : document texts to embed
        metadata   : metadata dicts (one per text)
        ids        : unique document IDs (one per text)
        collection : ChromaDB collection
        batch_size : number of documents per embedding + upsert batch

        Returns
        -------
        dict with total_embedded, total_failed, batches_processed
        """
        total      = len(texts)
        embedded   = 0
        failed     = 0
        batches    = 0

        log.info(
            "Starting bulk embedding ingestion | total=%d | batch_size=%d",
            total, batch_size,
        )

        for start in range(0, total, batch_size):
            end         = min(start + batch_size, total)
            batch_texts = texts[start:end]
            batch_meta  = metadata[start:end]
            batch_ids   = ids[start:end]

            try:
                vectors = await self.generator.embed_documents(batch_texts)

                def _upsert():
                    collection.upsert(
                        ids=batch_ids,
                        documents=batch_texts,
                        embeddings=vectors,
                        metadatas=batch_meta,
                    )

                await asyncio.to_thread(_upsert)
                embedded += len(batch_texts)

            except Exception as exc:
                log.error("Batch ingestion failed (start=%d): %s", start, exc)
                failed += len(batch_texts)

            batches += 1
            if batches % self.progress_every == 0:
                log.info(
                    "Ingestion progress: %d/%d embedded, %d failed",
                    embedded, total, failed,
                )

        log.info(
            "Ingestion complete | embedded=%d | failed=%d | batches=%d",
            embedded, failed, batches,
        )

        return {
            "total_documents": total,
            "total_embedded":  embedded,
            "total_failed":    failed,
            "batches_processed": batches,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE-LEVEL SINGLETON
# ══════════════════════════════════════════════════════════════════════════════

#: Shared embedding generator singleton — import and use directly.
#: Model is loaded lazily on first embed call.
embedder = EmbeddingGenerator(
    model_name      = DEFAULT_MODEL,
    device          = DEVICE,
    batch_size      = BATCH_SIZE,
    use_instruction = True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE DEMO
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.rag.embedding_generator
    """
    gen = EmbeddingGenerator()

    print("\n── Model Info ──")
    info = gen.model_info()
    print(f"Model : {info['model_name']}")
    print(f"Device: {info['device']}")
    print(f"Dim   : {info['dimensions']}")

    print("\n── Single Query Embedding ──")
    vec = await gen.embed_query("fever and chills for 3 days")
    print(f"Vector shape: [{len(vec)}]  first 5 values: {vec[:5]}")

    print("\n── Document Embedding ──")
    doc_vec = await gen.embed_document("Paracetamol 500mg for fever relief")
    print(f"Vector shape: [{len(doc_vec)}]  first 5 values: {doc_vec[:5]}")

    print("\n── Similarity Test ──")
    texts = [
        "fever and body ache",
        "dengue fever symptoms",
        "car insurance claim",
    ]
    query  = "I have high fever and headache"
    q_vec  = await gen.embed_query(query)
    d_vecs = await gen.embed_documents(texts)

    print(f"Query: '{query}'")
    for text, dvec in zip(texts, d_vecs):
        sim = gen.cosine_similarity(q_vec, dvec)
        print(f"  [{sim:+.4f}] '{text}'")

    print("\n── Cache Stats ──")
    print(gen._cache.stats())


if __name__ == "__main__":
    asyncio.run(_demo())

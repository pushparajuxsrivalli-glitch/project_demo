"""
reingest_insurance_policies.py
================================
One-time script to fix the insurance_policies ChromaDB collection.

The collection was created and documents were added to the metadata segment,
but the HNSW vector segment has 0 embeddings — meaning every similarity query
fails with:
    'float' object cannot be converted to 'Sequence'

This script:
1. Reads all 21 documents from the metadata segment (via ChromaDB's Python API)
2. Re-upserts them — this time with the correct EmbeddingGenerator, which will
   populate the HNSW vector index properly.

Run once from the project root:
    python reingest_insurance_policies.py

It is safe to run multiple times (upsert is idempotent).
"""

import asyncio
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s — %(message)s")
log = logging.getLogger("reingest")


async def main() -> None:
    # ── 1. Import the shared embedder and ChromaDB ────────────────────────────
    from backend.rag.embedding_generator import embedder
    import chromadb

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    log.info("ChromaDB path: %s", os.path.abspath(persist_dir))

    client = chromadb.PersistentClient(path=persist_dir)

    # ── 2. Open the collection WITHOUT an embedding function first,
    #       so we can read the raw stored documents.
    try:
        collection_read = client.get_collection(name="insurance_policies")
    except Exception as exc:
        log.error("Could not open collection: %s", exc)
        sys.exit(1)

    count = collection_read.count()
    log.info("Documents in collection (metadata count): %d", count)

    if count == 0:
        log.error("Collection is empty — nothing to re-ingest.")
        sys.exit(1)

    # ── 3. Fetch all records (documents + metadata + ids) ────────────────────
    log.info("Fetching all records...")
    result = collection_read.get(
        include=["documents", "metadatas"],
    )

    ids       = result["ids"]
    documents = result["documents"]
    metadatas = result["metadatas"]

    log.info("Fetched %d records", len(ids))

    # ── 4. Generate embeddings for all documents ──────────────────────────────
    log.info("Generating embeddings (this may take a few seconds on first run)...")
    vectors = await embedder.embed_documents(documents)
    log.info("Generated %d embedding vectors (dim=%d)", len(vectors), len(vectors[0]))

    # ── 5. Re-open the collection WITH the embedding function so metadata
    #       is consistent, then upsert with explicit embeddings.
    ef = embedder.as_chromadb_embedding_function()
    collection_write = client.get_or_create_collection(
        name="insurance_policies",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    # Upsert in batches of 50 to avoid memory spikes
    BATCH = 50
    total = len(ids)
    ingested = 0

    for start in range(0, total, BATCH):
        end = min(start + BATCH, total)
        collection_write.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=vectors[start:end],
            metadatas=metadatas[start:end],
        )
        ingested += end - start
        log.info("Upserted %d / %d", ingested, total)

    # ── 6. Verify ─────────────────────────────────────────────────────────────
    final_count = collection_write.count()
    log.info("Done. Collection now has %d documents.", final_count)

    # Quick smoke-test query
    log.info("Smoke-test query: 'hospitalization dengue fever coverage'")
    try:
        test = collection_write.query(
            query_texts=["hospitalization dengue fever coverage"],
            n_results=3,
            include=["documents", "distances"],
        )
        for i, (doc, dist) in enumerate(zip(test["documents"][0], test["distances"][0])):
            sim = round(1.0 - dist, 4)
            log.info("  [%d] sim=%.4f  %s", i + 1, sim, doc[:80])
        log.info("✅ RAG is working correctly.")
    except Exception as exc:
        log.error("Smoke-test query failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

"""
MediGraph AI — Semantic Memory
================================
Long-term semantic memory backed by ChromaDB + BGE embeddings.

Responsibilities
----------------
- Embed and store conversation turns, symptoms, diagnoses, and claim summaries
- Retrieve semantically similar past interactions for a patient
- Power the "recurring symptom" and "historical context" retrieval used by:
    * Conversation Memory Agent
    * Patient History Retrieval Agent
    * Medical Knowledge RAG
    * Insurance RAG

Collections
-----------
  semantic_memory       — per-patient conversation embeddings
  medical_knowledge     — static medical knowledge chunks (diseases, treatments)
  insurance_policies    — insurance policy clause chunks

Design
------
- Uses sentence-transformers BAAI/bge-small-en-v1.5 locally (no API key)
- ChromaDB runs in persistent mode at CHROMA_PERSIST_DIR from .env
- All collections use cosine distance
- Metadata filters allow per-patient retrieval without cross-contamination
- The module exposes a singleton `semantic_mem` initialised lazily on first use

Usage
-----
    from backend.memory.semantic_memory import semantic_mem

    # store a conversation turn
    await semantic_mem.store_message(
        patient_id="PAT_00291",
        session_id="CH_1091",
        role="user",
        content="I have been having fever for 3 days",
    )

    # retrieve similar past messages for context
    results = await semantic_mem.retrieve_similar(
        patient_id="PAT_00291",
        query="fever and chills",
        n_results=5,
    )

    # store a diagnosis summary
    await semantic_mem.store_diagnosis(
        patient_id="PAT_00291",
        session_id="CH_1091",
        diagnosis="Viral Fever",
        symptoms=["fever", "chills", "body pain"],
        confidence=88.0,
    )
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from datetime import datetime
from functools import lru_cache
from typing import Any, Optional

log = logging.getLogger("medigraph.semantic_memory")

# ── lazy imports so the module loads fast even if torch isn't ready ───────────
_chromadb = None
_sentence_transformer = None
_embedding_fn = None


def _get_chroma():
    global _chromadb
    if _chromadb is None:
        import chromadb  # noqa: PLC0415
        _chromadb = chromadb
    return _chromadb


def _get_embedding_function():
    """
    Build a ChromaDB-compatible embedding function backed by
    sentence-transformers BAAI/bge-small-en-v1.5.
    Falls back to ChromaDB's default embedding function if torch is unavailable.
    """
    global _embedding_fn
    if _embedding_fn is not None:
        return _embedding_fn

    try:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        device = os.getenv("EMBEDDING_DEVICE", "cpu")

        model = SentenceTransformer(model_name, device=device)
        log.info("Loaded embedding model: %s on %s", model_name, device)

        try:
            # ChromaDB >= 0.4.16 ships a proper EmbeddingFunction ABC
            from chromadb import EmbeddingFunction, Embeddings  # noqa: PLC0415

            class _BGEEmbeddingFunction(EmbeddingFunction):
                """Wraps SentenceTransformer for ChromaDB's EmbeddingFunction interface."""

                def __call__(self, input: list[str]) -> Embeddings:  # noqa: A002
                    return model.encode(
                        input,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ).tolist()

        except ImportError:
            # Older ChromaDB — plain callable class is fine
            class _BGEEmbeddingFunction:  # type: ignore[no-redef]
                def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
                    return model.encode(
                        input,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ).tolist()

        _embedding_fn = _BGEEmbeddingFunction()
    except ImportError:
        log.warning(
            "sentence-transformers not available — "
            "falling back to ChromaDB default embeddings."
        )
        chromadb = _get_chroma()
        _embedding_fn = chromadb.utils.embedding_functions.DefaultEmbeddingFunction()

    return _embedding_fn


# ── stable document ID helper ─────────────────────────────────────────────────

def _doc_id(*parts: str) -> str:
    """Generate a stable, deterministic document ID from string parts."""
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


# ══════════════════════════════════════════════════════════════════════════════
#  SEMANTIC MEMORY
# ══════════════════════════════════════════════════════════════════════════════

class SemanticMemory:
    """
    Manages all ChromaDB collections for MediGraph AI.

    Collections
    -----------
    semantic_memory     — patient conversation turns + diagnosis summaries
    medical_knowledge   — static medical knowledge base chunks
    insurance_policies  — insurance policy clause chunks

    All write operations are wrapped in asyncio.to_thread() so they don't
    block the FastAPI event loop (ChromaDB is synchronous).
    """

    # collection names
    COLLECTION_MEMORY    = "semantic_memory"
    COLLECTION_MEDICAL   = "medical_knowledge"
    COLLECTION_INSURANCE = "insurance_policies"

    def __init__(self) -> None:
        self._client = None
        self._collections: dict[str, Any] = {}
        self._initialised = False

    # ── initialisation ────────────────────────────────────────────────────────

    def _init_sync(self) -> None:
        """Synchronous init — called once from async init() via to_thread."""
        chromadb = _get_chroma()
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        os.makedirs(persist_dir, exist_ok=True)

        self._client = chromadb.PersistentClient(path=persist_dir)
        ef = _get_embedding_function()

        # get-or-create each collection
        for name in (
            self.COLLECTION_MEMORY,
            self.COLLECTION_MEDICAL,
            self.COLLECTION_INSURANCE,
        ):
            self._collections[name] = self._client.get_or_create_collection(
                name=name,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
            log.info("ChromaDB collection ready: %s", name)

        self._initialised = True
        log.info("SemanticMemory initialised at %s", persist_dir)

    async def init(self) -> None:
        """Async wrapper — call once at application startup."""
        if not self._initialised:
            await asyncio.to_thread(self._init_sync)

    def _col(self, name: str):
        if not self._initialised:
            raise RuntimeError(
                "SemanticMemory not initialised. Call await semantic_mem.init() first."
            )
        return self._collections[name]

    # ══════════════════════════════════════════════════════════════════════════
    #  SEMANTIC MEMORY COLLECTION  (per-patient conversation embeddings)
    # ══════════════════════════════════════════════════════════════════════════

    async def store_message(
        self,
        patient_id: str,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Embed and store a single conversation turn.

        Returns the document ID.
        """
        doc_id = _doc_id(patient_id, session_id, role, content[:64])
        ts = datetime.utcnow().isoformat()
        meta = {
            "patient_id": patient_id,
            "session_id": session_id,
            "role": role,
            "timestamp": ts,
            "type": "message",
            **(metadata or {}),
        }

        def _write():
            self._col(self.COLLECTION_MEMORY).upsert(
                ids=[doc_id],
                documents=[content],
                metadatas=[meta],
            )

        await asyncio.to_thread(_write)
        return doc_id

    async def store_diagnosis(
        self,
        patient_id: str,
        session_id: str,
        diagnosis: str,
        symptoms: list[str],
        confidence: Optional[float] = None,
        routing_decision: Optional[str] = None,
    ) -> str:
        """
        Embed and store a diagnosis summary so it can be retrieved in future
        sessions when the patient presents similar symptoms.
        """
        text = (
            f"Diagnosis: {diagnosis}. "
            f"Symptoms: {', '.join(symptoms)}. "
            f"Confidence: {confidence}%."
        )
        doc_id = _doc_id(patient_id, session_id, "diagnosis", diagnosis)
        meta = {
            "patient_id": patient_id,
            "session_id": session_id,
            "type": "diagnosis",
            "diagnosis": diagnosis,
            "symptoms": ", ".join(symptoms),
            "confidence": confidence or 0.0,
            "routing_decision": routing_decision or "",
            "timestamp": datetime.utcnow().isoformat(),
        }

        def _write():
            self._col(self.COLLECTION_MEMORY).upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[meta],
            )

        await asyncio.to_thread(_write)
        return doc_id

    async def store_claim_summary(
        self,
        patient_id: str,
        session_id: str,
        claim_type: str,
        description: str,
        amount: Optional[float],
        status: str,
        fraud_risk: Optional[str] = None,
    ) -> str:
        """
        Embed and store an insurance claim summary for future retrieval
        and fraud pattern detection.
        """
        text = (
            f"Insurance claim: {claim_type}. "
            f"Description: {description}. "
            f"Amount: Rs {amount}. Status: {status}."
        )
        doc_id = _doc_id(patient_id, session_id, "claim", claim_type)
        meta = {
            "patient_id": patient_id,
            "session_id": session_id,
            "type": "claim",
            "claim_type": claim_type,
            "amount": amount or 0.0,
            "status": status,
            "fraud_risk": fraud_risk or "Low",
            "timestamp": datetime.utcnow().isoformat(),
        }

        def _write():
            self._col(self.COLLECTION_MEMORY).upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[meta],
            )

        await asyncio.to_thread(_write)
        return doc_id

    async def retrieve_similar(
        self,
        patient_id: str,
        query: str,
        n_results: int = 5,
        doc_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-k semantically similar documents from
        semantic_memory scoped to a specific patient.

        Parameters
        ----------
        patient_id : str
            Only retrieve docs belonging to this patient.
        query : str
            Natural-language query to embed and search against.
        n_results : int
            Maximum number of results to return.
        doc_type : str, optional
            Filter by "message" | "diagnosis" | "claim".

        Returns
        -------
        list of dicts with keys: id, document, metadata, distance
        """
        # ChromaDB >= 0.5 requires $and for multi-key filters
        if doc_type:
            where: dict[str, Any] = {
                "$and": [
                    {"patient_id": {"$eq": patient_id}},
                    {"type": {"$eq": doc_type}},
                ]
            }
        else:
            where: dict[str, Any] = {"patient_id": {"$eq": patient_id}}

        def _query():
            return self._col(self.COLLECTION_MEMORY).query(
                query_texts=[query],
                n_results=min(n_results, 10),
                where=where,
                include=["documents", "metadatas", "distances"],
            )

        try:
            result = await asyncio.to_thread(_query)
        except Exception as exc:
            log.warning("Semantic retrieval failed: %s", exc)
            return []

        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        ids = result.get("ids", [[]])[0]

        return [
            {
                "id": ids[i],
                "document": docs[i],
                "metadata": metas[i],
                "distance": distances[i],
                "similarity": round(1 - distances[i], 4),
            }
            for i in range(len(docs))
        ]

    async def get_patient_history_context(
        self,
        patient_id: str,
        current_symptoms: list[str],
        n_results: int = 5,
    ) -> str:
        """
        Build a natural-language context string from a patient's past
        diagnoses that match the current symptoms.
        Used by the Patient History Retrieval Agent to inject into the prompt.
        """
        query = "symptoms: " + ", ".join(current_symptoms)
        results = await self.retrieve_similar(
            patient_id=patient_id,
            query=query,
            n_results=n_results,
            doc_type="diagnosis",
        )

        if not results:
            return "No relevant historical diagnoses found."

        lines = ["Past relevant diagnoses for this patient:"]
        for r in results:
            meta = r["metadata"]
            lines.append(
                f"- {meta.get('diagnosis', 'Unknown')} "
                f"(symptoms: {meta.get('symptoms', '')}, "
                f"confidence: {meta.get('confidence', '')}%, "
                f"date: {meta.get('timestamp', '')[:10]})"
            )
        return "\n".join(lines)

    async def delete_patient_data(self, patient_id: str) -> int:
        """
        Delete all semantic memory entries for a patient.
        Returns number of documents deleted.
        """
        def _delete():
            col = self._col(self.COLLECTION_MEMORY)
            result = col.get(where={"patient_id": patient_id})
            ids = result.get("ids", [])
            if ids:
                col.delete(ids=ids)
            return len(ids)

        deleted = await asyncio.to_thread(_delete)
        log.info("Deleted %d semantic memory docs for patient %s", deleted, patient_id)
        return deleted

    # ══════════════════════════════════════════════════════════════════════════
    #  MEDICAL KNOWLEDGE COLLECTION
    # ══════════════════════════════════════════════════════════════════════════

    async def store_medical_knowledge(
        self,
        doc_id: str,
        content: str,
        category: str,
        source: str = "medical_textbook",
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Store a medical knowledge chunk (disease description, treatment
        protocol, drug info) into the medical_knowledge collection.
        Called during the initial knowledge base ingestion.
        """
        meta = {
            "category": category,       # disease | treatment | drug | symptom
            "source": source,
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }

        def _write():
            self._col(self.COLLECTION_MEDICAL).upsert(
                ids=[doc_id],
                documents=[content],
                metadatas=[meta],
            )

        await asyncio.to_thread(_write)

    async def retrieve_medical_knowledge(
        self,
        query: str,
        n_results: int = 5,
        category: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant medical knowledge chunks.
        Used by the Medical Knowledge Retrieval Agent (RAG).
        """
        where = {}
        if category:
            where["category"] = category

        def _query():
            kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": min(n_results, 20),
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            return self._col(self.COLLECTION_MEDICAL).query(**kwargs)

        try:
            result = await asyncio.to_thread(_query)
        except Exception as exc:
            log.warning("Medical knowledge retrieval failed: %s", exc)
            return []

        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        return [
            {
                "document": docs[i],
                "metadata": metas[i],
                "similarity": round(1 - distances[i], 4),
            }
            for i in range(len(docs))
        ]

    # ══════════════════════════════════════════════════════════════════════════
    #  INSURANCE POLICIES COLLECTION
    # ══════════════════════════════════════════════════════════════════════════

    async def store_insurance_policy(
        self,
        doc_id: str,
        content: str,
        policy_name: str,
        clause_type: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Store an insurance policy clause chunk.
        Called during policy ingestion / onboarding.

        clause_type examples: coverage | exclusion | reimbursement | limit | definition
        """
        meta = {
            "policy_name": policy_name,
            "clause_type": clause_type,
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }

        def _write():
            self._col(self.COLLECTION_INSURANCE).upsert(
                ids=[doc_id],
                documents=[content],
                metadatas=[meta],
            )

        await asyncio.to_thread(_write)

    async def retrieve_insurance_policy(
        self,
        query: str,
        n_results: int = 5,
        clause_type: Optional[str] = None,
        policy_name: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant insurance policy clauses.
        Used by the Insurance Policy Retrieval Agent (RAG).

        Parameters
        ----------
        query       : claim description or symptom text to match against policies
        clause_type : filter to specific clause types (e.g. "coverage")
        policy_name : filter to a specific insurance policy document
        """
        where: dict[str, Any] = {}
        if clause_type:
            where["clause_type"] = clause_type
        if policy_name:
            where["policy_name"] = policy_name

        def _query():
            kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": min(n_results, 20),
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            return self._col(self.COLLECTION_INSURANCE).query(**kwargs)

        try:
            result = await asyncio.to_thread(_query)
        except Exception as exc:
            log.warning("Insurance policy retrieval failed: %s", exc)
            return []

        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        return [
            {
                "document": docs[i],
                "metadata": metas[i],
                "similarity": round(1 - distances[i], 4),
            }
            for i in range(len(docs))
        ]

    async def build_policy_context(
        self,
        claim_description: str,
        claim_type: str,
        n_results: int = 4,
    ) -> str:
        """
        Build a natural-language policy context block from retrieved clauses.
        Injected into the Insurance Validation Agent prompt.
        """
        query = f"{claim_type} claim: {claim_description}"
        results = await self.retrieve_insurance_policy(
            query=query,
            n_results=n_results,
        )

        if not results:
            return "No matching insurance policy clauses found."

        lines = ["Relevant insurance policy clauses:"]
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            lines.append(
                f"\n[Clause {i}] Policy: {meta.get('policy_name', 'Unknown')} "
                f"| Type: {meta.get('clause_type', '')} "
                f"| Relevance: {r['similarity']:.0%}\n"
                f"{r['document']}"
            )
        return "\n".join(lines)

    # ══════════════════════════════════════════════════════════════════════════
    #  COLLECTION STATS
    # ══════════════════════════════════════════════════════════════════════════

    async def collection_stats(self) -> dict[str, int]:
        """Return document counts for all collections."""
        def _count():
            return {
                name: self._collections[name].count()
                for name in (
                    self.COLLECTION_MEMORY,
                    self.COLLECTION_MEDICAL,
                    self.COLLECTION_INSURANCE,
                )
            }

        return await asyncio.to_thread(_count)

    def __repr__(self) -> str:
        status = "ready" if self._initialised else "uninitialised"
        return f"<SemanticMemory [{status}]>"


# ── Module-level singleton ─────────────────────────────────────────────────────
semantic_mem = SemanticMemory()

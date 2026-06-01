"""
MediGraph AI — Insurance RAG Pipeline
========================================
Retrieval-Augmented Generation pipeline for the insurance policy knowledge base.

Responsibilities
----------------
- Manage the ChromaDB `insurance_policies` collection lifecycle:
    * ingestion of policy clauses, coverage rules, exclusions, reimbursement
      schedules, pre-authorization requirements, TPA guidelines
    * retrieval of policy-relevant chunks at query time
    * collection versioning and refresh management
- Provide high-level query methods tailored to each insurance agent's needs:
    * retrieve_for_claim_validation()   — Claims Validation Agent
    * retrieve_coverage_clauses()       — coverage confirmation
    * retrieve_exclusions()             — exclusion detection
    * retrieve_reimbursement_rules()    — payout calculation
    * retrieve_fraud_patterns()         — Fraud Detection Agent
    * retrieve_preauth_requirements()   — pre-authorization checks
- Apply metadata filtering to scope retrieval:
    * by clause_type (coverage | exclusion | reimbursement | preauth | fraud | definition)
    * by policy_name
    * by claim_type (Hospitalization | Pharmacy | Surgery | Lab | …)
- Post-process results:
    * deduplicate by content hash
    * format into prompt-injectable policy context blocks
    * extract structured fields (limits, exclusions, waiting periods)

FIX (event-loop cross-contamination)
-------------------------------------
ChromaDB's PersistentClient uses internal threading.Lock / asyncio.Lock objects
that are bound to the OS thread / event loop in which they are first created.
When ChromaDB collection methods are dispatched through asyncio.to_thread() they
run in *worker* threads that share the same underlying loop, but the lock was
created on the *main* thread — which triggers the dreaded:

    "is bound to a different event loop"

The solution used here is to pin ALL ChromaDB I/O to a single dedicated
ThreadPoolExecutor with max_workers=1.  Because only one thread ever touches
the ChromaDB client, there is no cross-thread lock contention.  The executor is
created once at import time and reused for the lifetime of the process.

Knowledge Base Schema (ChromaDB documents)
------------------------------------------
Each document stored in the `insurance_policies` collection has:

  content  : str  — the policy clause / rule text
  metadata : {
      "clause_type"  : coverage | exclusion | reimbursement | preauth | fraud | definition | limit
      "policy_name"  : str   — policy product name (e.g. "Star Health Medi Classic")
      "claim_type"   : str   — Hospitalization | Pharmacy | Surgery | Lab | General | All
      "insurer"      : str   — insurance company name
      "version"      : str   — policy version / year
      "section"      : str   — policy section reference (e.g. "Section 3.2")
      "waiting_period": str  — waiting period if applicable
      "ingested_at"  : str   — ISO timestamp
  }
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

log = logging.getLogger("medigraph.insurance_rag")

# ── Constants ─────────────────────────────────────────────────────────────────
COLLECTION_NAME  = "insurance_policies"
KB_VERSION       = "1.0"
MIN_SIMILARITY   = 0.18   # lower threshold for policy retrieval (varied language)
MAX_RESULTS_HARD = 20

# ── Dedicated single-threaded executor for ALL ChromaDB operations ────────────
# This prevents the "bound to a different event loop" error that occurs when
# ChromaDB's internal asyncio/threading locks are accessed from multiple threads.
_CHROMA_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chroma_rag")

# ── Clause type constants ─────────────────────────────────────────────────────
CLAUSE_COVERAGE      = "coverage"
CLAUSE_EXCLUSION     = "exclusion"
CLAUSE_REIMBURSEMENT = "reimbursement"
CLAUSE_PREAUTH       = "preauth"
CLAUSE_FRAUD         = "fraud"
CLAUSE_DEFINITION    = "definition"
CLAUSE_LIMIT         = "limit"
CLAUSE_WAITPERIOD    = "waiting_period"

# ── Claim type constants ──────────────────────────────────────────────────────
CLAIM_HOSPITALIZATION = "Hospitalization"
CLAIM_PHARMACY        = "Pharmacy"
CLAIM_SURGERY         = "Surgery"
CLAIM_LAB             = "Lab Tests"
CLAIM_DAYCARE         = "Day Care"
CLAIM_DOMICILIARY     = "Domiciliary"
CLAIM_GENERAL         = "General"


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PolicyChunk:
    """A single retrieved insurance policy knowledge chunk."""
    chunk_id:    str
    content:     str
    similarity:  float
    clause_type: str
    policy_name: str  = ""
    claim_type:  str  = ""
    insurer:     str  = ""
    section:     str  = ""
    waiting_period: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id":      self.chunk_id,
            "content":       self.content,
            "similarity":    round(self.similarity, 4),
            "clause_type":   self.clause_type,
            "policy_name":   self.policy_name,
            "claim_type":    self.claim_type,
            "insurer":       self.insurer,
            "section":       self.section,
        }


@dataclass
class InsuranceRAGResult:
    """Aggregated result of an insurance policy RAG retrieval."""
    chunks:      list[PolicyChunk]  = field(default_factory=list)
    query:       str                = ""
    total_found: int                = 0
    from_cache:  bool               = False

    @property
    def has_results(self) -> bool:
        return len(self.chunks) > 0

    def get_by_clause_type(self, clause_type: str) -> list[PolicyChunk]:
        return [c for c in self.chunks if c.clause_type == clause_type]

    def get_coverage_chunks(self) -> list[PolicyChunk]:
        return self.get_by_clause_type(CLAUSE_COVERAGE)

    def get_exclusion_chunks(self) -> list[PolicyChunk]:
        return self.get_by_clause_type(CLAUSE_EXCLUSION)

    def get_limit_chunks(self) -> list[PolicyChunk]:
        return self.get_by_clause_type(CLAUSE_LIMIT)

    def build_policy_context_block(
        self,
        max_chars_per_chunk: int = 600,
        max_chunks: int = 6,
    ) -> str:
        """
        Build a formatted context string ready for LLM injection.
        Grouped by clause type for clarity.
        """
        if not self.chunks:
            return f"No relevant policy clauses found for: {self.query}"

        lines = [f"=== INSURANCE POLICY CONTEXT: {self.query.upper()[:60]} ==="]
        by_type: dict[str, list[PolicyChunk]] = {}
        for chunk in self.chunks[:max_chunks]:
            by_type.setdefault(chunk.clause_type, []).append(chunk)

        type_labels = {
            CLAUSE_COVERAGE:      "COVERAGE",
            CLAUSE_EXCLUSION:     "EXCLUSIONS",
            CLAUSE_REIMBURSEMENT: "REIMBURSEMENT RULES",
            CLAUSE_PREAUTH:       "PRE-AUTHORIZATION",
            CLAUSE_LIMIT:         "COVERAGE LIMITS",
            CLAUSE_WAITPERIOD:    "WAITING PERIODS",
            CLAUSE_FRAUD:         "FRAUD INDICATORS",
            CLAUSE_DEFINITION:    "DEFINITIONS",
        }

        priority_order = [
            CLAUSE_COVERAGE, CLAUSE_EXCLUSION, CLAUSE_LIMIT,
            CLAUSE_REIMBURSEMENT, CLAUSE_PREAUTH, CLAUSE_WAITPERIOD,
            CLAUSE_FRAUD, CLAUSE_DEFINITION,
        ]

        for ct in priority_order:
            chunks_of_type = by_type.get(ct, [])
            if not chunks_of_type:
                continue
            label = type_labels.get(ct, ct.upper())
            lines.append(f"\n── {label} ──")
            for chunk in chunks_of_type[:2]:
                text = chunk.content.strip()
                if len(text) > max_chars_per_chunk:
                    text = text[:max_chars_per_chunk] + "…"
                lines.append(f"  {text}")
                lines.append(
                    f"  [Relevance: {chunk.similarity:.0%} | "
                    f"Policy: {chunk.policy_name} | "
                    f"Section: {chunk.section}]"
                )
        lines.append("=" * 50)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query":       self.query,
            "total_found": self.total_found,
            "chunks":      [c.to_dict() for c in self.chunks],
        }


# ══════════════════════════════════════════════════════════════════════════════
#  INSURANCE RAG PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class InsuranceRAGPipeline:
    """
    Full insurance policy RAG pipeline backed by ChromaDB + BGE embeddings.

    Provides high-level retrieval methods for each downstream insurance agent
    while abstracting all ChromaDB operations behind an async API.

    IMPORTANT: All ChromaDB calls are dispatched through a single-threaded
    dedicated executor (_CHROMA_EXECUTOR) to avoid event-loop cross-
    contamination errors caused by ChromaDB's internal lock objects.
    """

    def __init__(self) -> None:
        self._collection = None
        self._initialised = False
        self._init_lock = threading.Lock()  # guards _init_sync_once

    # ── Helper: run a callable in the dedicated ChromaDB thread ──────────────

    async def _run_in_chroma_thread(self, fn):
        """
        Run a synchronous callable in the single dedicated ChromaDB thread.
        This ensures all ChromaDB lock objects are always accessed from the
        same OS thread, avoiding "bound to a different event loop" errors.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_CHROMA_EXECUTOR, fn)

    # ── Initialisation ────────────────────────────────────────────────────────

    async def _ensure_ready(self) -> None:
        if self._initialised:
            return
        await self._run_in_chroma_thread(self._init_sync_once)

    def _init_sync_once(self) -> None:
        with self._init_lock:
            if not self._initialised:
                self._init_sync()

    def _init_sync(self) -> None:
        """Synchronous ChromaDB setup — always runs inside _CHROMA_EXECUTOR."""
        import chromadb  # noqa
        from backend.rag.embedding_generator import embedder  # noqa

        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        os.makedirs(persist_dir, exist_ok=True)

        client = chromadb.PersistentClient(path=persist_dir)
        ef = embedder.as_chromadb_embedding_function()

        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._initialised = True
        count = self._collection.count()
        log.info(
            "InsuranceRAG ready | collection=%s | documents=%d",
            COLLECTION_NAME, count,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  CORE RETRIEVAL
    # ══════════════════════════════════════════════════════════════════════════

    async def _retrieve(
        self,
        query:       str,
        n_results:   int                = 5,
        clause_type: Optional[str]      = None,
        claim_type:  Optional[str]      = None,
        policy_name: Optional[str]      = None,
    ) -> list[PolicyChunk]:
        """
        Core retrieval method — queries ChromaDB and returns PolicyChunks.
        All ChromaDB I/O is pinned to _CHROMA_EXECUTOR to prevent event-loop
        cross-contamination.
        """
        await self._ensure_ready()

        # Build ChromaDB where filter.
        # ChromaDB requires multiple conditions wrapped in $and.
        conditions: list[dict] = []
        if clause_type:
            conditions.append({"clause_type": {"$eq": clause_type}})
        if claim_type:
            conditions.append({"claim_type": {"$in": [claim_type, CLAIM_GENERAL, "All"]}})
        if policy_name:
            conditions.append({"policy_name": {"$eq": policy_name}})

        if len(conditions) == 0:
            where: dict[str, Any] = {}
        elif len(conditions) == 1:
            where = conditions[0]
        else:
            where = {"$and": conditions}

        n = min(n_results, MAX_RESULTS_HARD)

        def _query():
            kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results":   n,
                "include":     ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            return self._collection.query(**kwargs)

        try:
            result = await self._run_in_chroma_thread(_query)
        except Exception as exc:
            log.warning("Insurance RAG query failed: %s", exc)
            # fallback: query without filters
            try:
                def _query_fallback():
                    return self._collection.query(
                        query_texts=[query],
                        n_results=n,
                        include=["documents", "metadatas", "distances"],
                    )
                result = await self._run_in_chroma_thread(_query_fallback)
            except Exception as exc2:
                log.error("Insurance RAG fallback query also failed: %s", exc2)
                return []

        docs      = result.get("documents", [[]])[0]
        metas     = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        ids       = result.get("ids", [[]])[0]

        chunks: list[PolicyChunk] = []
        for i in range(len(docs)):
            sim = round(1.0 - distances[i], 4)
            if sim < MIN_SIMILARITY:
                continue
            meta = metas[i] if i < len(metas) else {}
            chunks.append(PolicyChunk(
                chunk_id     = ids[i] if i < len(ids) else f"chunk_{i}",
                content      = docs[i],
                similarity   = sim,
                clause_type  = meta.get("clause_type", ""),
                policy_name  = meta.get("policy_name", ""),
                claim_type   = meta.get("claim_type", ""),
                insurer      = meta.get("insurer", ""),
                section      = meta.get("section", ""),
                waiting_period = meta.get("waiting_period", ""),
            ))

        return chunks

    async def _multi_retrieve(
        self,
        queries:     list[str],
        n_each:      int           = 4,
        clause_type: Optional[str] = None,
        claim_type:  Optional[str] = None,
    ) -> list[PolicyChunk]:
        """Fire multiple retrieval queries concurrently and merge."""
        tasks = [
            self._retrieve(q, n_results=n_each, clause_type=clause_type, claim_type=claim_type)
            for q in queries
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen_ids: set[str] = set()
        merged: list[PolicyChunk] = []

        for batch in results:
            if isinstance(batch, Exception):
                log.warning("Multi-retrieve partial failure: %s", batch)
                continue
            for chunk in batch:
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    merged.append(chunk)

        merged.sort(key=lambda c: c.similarity, reverse=True)
        return merged

    # ══════════════════════════════════════════════════════════════════════════
    #  HIGH-LEVEL RETRIEVAL METHODS
    # ══════════════════════════════════════════════════════════════════════════

    async def retrieve_for_claim_validation(
        self,
        claim_type:        str,
        claim_description: str,
        amount:            float               = 0.0,
        hospital_name:     str                 = "",
        policy_name:       Optional[str]       = None,
        n_results:         int                 = 6,
    ) -> InsuranceRAGResult:
        """
        Retrieve all policy-relevant chunks for claim validation.
        Fires concurrent queries for coverage, exclusions, and limits.

        Used by: ClaimsValidationAgent, InsurancePolicyRetrievalAgent
        """
        base_query = f"{claim_type} insurance claim: {claim_description}"
        amount_note = f" Amount: Rs {amount:,.0f}." if amount else ""

        queries_coverage    = [base_query + amount_note, f"{claim_type} coverage policy"]
        queries_exclusions  = [f"{claim_type} exclusion", f"what is not covered {claim_type}"]
        queries_limits      = [f"{claim_type} sum insured limit sub-limit", f"{claim_type} maximum coverage"]

        coverage_task   = self._multi_retrieve(queries_coverage,   n_each=3, clause_type=CLAUSE_COVERAGE,      claim_type=claim_type)
        exclusion_task  = self._multi_retrieve(queries_exclusions,  n_each=3, clause_type=CLAUSE_EXCLUSION,     claim_type=claim_type)
        limit_task      = self._multi_retrieve(queries_limits,      n_each=2, clause_type=CLAUSE_LIMIT,         claim_type=claim_type)
        reimburse_task  = self._retrieve(base_query, n_results=2,   clause_type=CLAUSE_REIMBURSEMENT, claim_type=claim_type)

        coverage_chunks, exclusion_chunks, limit_chunks, reimburse_chunks = await asyncio.gather(
            coverage_task, exclusion_task, limit_task, reimburse_task
        )

        all_chunks = coverage_chunks + exclusion_chunks + limit_chunks + reimburse_chunks
        seen: set[str] = set()
        unique: list[PolicyChunk] = []
        for chunk in sorted(all_chunks, key=lambda c: c.similarity, reverse=True):
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                unique.append(chunk)

        return InsuranceRAGResult(
            chunks=unique[:n_results],
            query=base_query,
            total_found=len(unique),
        )

    async def retrieve_coverage_clauses(
        self,
        claim_type:  str,
        description: str               = "",
        policy_name: Optional[str]     = None,
        n_results:   int               = 4,
    ) -> InsuranceRAGResult:
        """
        Retrieve coverage confirmation clauses.
        Used by: ClaimsValidationAgent
        """
        query = f"{claim_type} coverage: {description}" if description else f"{claim_type} is covered"
        chunks = await self._retrieve(
            query=query,
            n_results=n_results,
            clause_type=CLAUSE_COVERAGE,
            claim_type=claim_type,
            policy_name=policy_name,
        )
        return InsuranceRAGResult(chunks=chunks, query=query, total_found=len(chunks))

    async def retrieve_exclusions(
        self,
        claim_type:  str,
        description: str               = "",
        policy_name: Optional[str]     = None,
        n_results:   int               = 4,
    ) -> InsuranceRAGResult:
        """
        Retrieve exclusion clauses relevant to the claim.
        Used by: ClaimsValidationAgent
        """
        queries = [
            f"{claim_type} exclusion not covered",
            f"what is excluded from {claim_type} policy",
        ]
        if description:
            queries.append(f"exclusion for {description}")

        chunks = await self._multi_retrieve(
            queries=queries,
            n_each=n_results,
            clause_type=CLAUSE_EXCLUSION,
            claim_type=claim_type,
        )
        return InsuranceRAGResult(
            chunks=chunks[:n_results],
            query=", ".join(queries[:2]),
            total_found=len(chunks),
        )

    async def retrieve_reimbursement_rules(
        self,
        claim_type: str,
        amount:     float          = 0.0,
        n_results:  int            = 4,
    ) -> InsuranceRAGResult:
        """
        Retrieve reimbursement calculation rules.
        Used by: ClaimsValidationAgent
        """
        query = f"{claim_type} reimbursement amount Rs {amount:.0f} how calculated"
        chunks = await self._retrieve(
            query=query,
            n_results=n_results,
            clause_type=CLAUSE_REIMBURSEMENT,
            claim_type=claim_type,
        )
        # fallback to limit clauses
        if not chunks:
            chunks = await self._retrieve(
                query=f"{claim_type} maximum payout limit deductible",
                n_results=n_results,
                clause_type=CLAUSE_LIMIT,
            )
        return InsuranceRAGResult(
            chunks=chunks,
            query=query,
            total_found=len(chunks),
        )

    async def retrieve_fraud_patterns(
        self,
        claim_description: str,
        claim_type:        str               = CLAIM_GENERAL,
        amount:            float             = 0.0,
        n_results:         int               = 4,
    ) -> InsuranceRAGResult:
        """
        Retrieve known fraud patterns relevant to the claim.
        Used by: FraudDetectionAgent
        """
        queries = [
            f"fraud indicators {claim_type} claim",
            f"suspicious {claim_type} claim pattern",
            "common insurance fraud signs hospital bill",
        ]
        if amount > 50000:
            queries.append("high value claim fraud indicators")

        chunks = await self._multi_retrieve(
            queries=queries,
            n_each=n_results,
            clause_type=CLAUSE_FRAUD,
        )

        # If no specific fraud patterns found, retrieve general fraud guidance
        if not chunks:
            chunks = await self._retrieve(
                query="insurance fraud detection indicators",
                n_results=n_results,
            )

        return InsuranceRAGResult(
            chunks=chunks[:n_results],
            query=claim_description,
            total_found=len(chunks),
        )

    async def retrieve_preauth_requirements(
        self,
        claim_type:   str,
        hospital_name: str              = "",
        n_results:    int               = 3,
    ) -> InsuranceRAGResult:
        """
        Retrieve pre-authorization requirements.
        Used by: ClaimsValidationAgent
        """
        query = f"{claim_type} pre-authorization cashless network hospital requirements"
        chunks = await self._retrieve(
            query=query,
            n_results=n_results,
            clause_type=CLAUSE_PREAUTH,
            claim_type=claim_type,
        )
        return InsuranceRAGResult(
            chunks=chunks,
            query=query,
            total_found=len(chunks),
        )

    async def retrieve_waiting_periods(
        self,
        claim_type:  str,
        policy_name: Optional[str] = None,
        n_results:   int           = 3,
    ) -> InsuranceRAGResult:
        """
        Retrieve waiting period clauses.
        Used by: ClaimsValidationAgent
        """
        query = f"{claim_type} waiting period days months before coverage"
        chunks = await self._retrieve(
            query=query,
            n_results=n_results,
            clause_type=CLAUSE_WAITPERIOD,
            claim_type=claim_type,
        )
        return InsuranceRAGResult(
            chunks=chunks,
            query=query,
            total_found=len(chunks),
        )

    async def retrieve_policy_definitions(
        self,
        term: str,
        n_results: int = 3,
    ) -> InsuranceRAGResult:
        """
        Retrieve policy definition clauses for specific terms.
        """
        query = f"definition of {term} in insurance policy"
        chunks = await self._retrieve(
            query=query,
            n_results=n_results,
            clause_type=CLAUSE_DEFINITION,
        )
        return InsuranceRAGResult(
            chunks=chunks,
            query=query,
            total_found=len(chunks),
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  INGESTION
    # ══════════════════════════════════════════════════════════════════════════

    async def ingest(
        self,
        content:      str,
        doc_id:       str,
        clause_type:  str,
        policy_name:  str          = "General Insurance Policy",
        claim_type:   str          = "All",
        insurer:      str          = "",
        section:      str          = "",
        waiting_period: str        = "",
        extra_meta:   Optional[dict] = None,
    ) -> None:
        """Embed and store a single policy chunk."""
        await self._ensure_ready()

        meta: dict[str, Any] = {
            "clause_type":    clause_type,
            "policy_name":    policy_name,
            "claim_type":     claim_type,
            "insurer":        insurer,
            "section":        section,
            "waiting_period": waiting_period,
            "version":        KB_VERSION,
            "ingested_at":    datetime.utcnow().isoformat(),
            **(extra_meta or {}),
        }

        def _upsert():
            self._collection.upsert(
                ids=[doc_id],
                documents=[content],
                metadatas=[meta],
            )

        await self._run_in_chroma_thread(_upsert)

    async def ingest_batch(self, items: list[dict[str, Any]]) -> int:
        """
        Ingest multiple policy items.
        Each item must have: id, content, clause_type.
        Returns number successfully ingested.
        """
        await self._ensure_ready()
        count = 0
        for item in items:
            try:
                await self.ingest(
                    content       = item["content"],
                    doc_id        = item["id"],
                    clause_type   = item.get("clause_type", CLAUSE_DEFINITION),
                    policy_name   = item.get("policy_name", "General Insurance Policy"),
                    claim_type    = item.get("claim_type", "All"),
                    insurer       = item.get("insurer", ""),
                    section       = item.get("section", ""),
                    waiting_period = item.get("waiting_period", ""),
                )
                count += 1
            except Exception as exc:
                log.warning("Failed to ingest policy item %s: %s", item.get("id"), exc)
        log.info("Ingested %d/%d insurance policy items", count, len(items))
        return count

    # ══════════════════════════════════════════════════════════════════════════
    #  KNOWLEDGE BASE SEEDING
    # ══════════════════════════════════════════════════════════════════════════

    async def seed_knowledge_base(self, force: bool = False) -> int:
        """
        Seed the ChromaDB collection with baseline insurance policy knowledge.
        Skips if collection already has documents (unless force=True).
        """
        await self._ensure_ready()

        def _count():
            return self._collection.count()

        existing = await self._run_in_chroma_thread(_count)
        if existing > 0 and not force:
            log.info(
                "Insurance knowledge base already seeded (%d docs) — skipping",
                existing,
            )
            return 0

        seed_items = _get_seed_policy_knowledge()
        ingested = await self.ingest_batch(seed_items)
        log.info("Insurance knowledge base seeded | %d items ingested", ingested)
        return ingested

    async def count(self) -> int:
        await self._ensure_ready()
        def _count():
            return self._collection.count()
        return await self._run_in_chroma_thread(_count)

    def __repr__(self) -> str:
        status = "ready" if self._initialised else "uninitialised"
        return f"<InsuranceRAGPipeline [{status}]>"


# ══════════════════════════════════════════════════════════════════════════════
#  SEED POLICY KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════

def _get_seed_policy_knowledge() -> list[dict[str, Any]]:
    """Return the baseline insurance policy seed items."""
    return [
        # ── Hospitalization — Coverage ────────────────────────────────────────
        {
            "id": "hosp_cov_001", "clause_type": CLAUSE_COVERAGE, "claim_type": CLAIM_HOSPITALIZATION,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 3.1",
            "content": (
                "Hospitalization Coverage: The policy covers in-patient hospitalization expenses "
                "for a minimum of 24 consecutive hours. Covered expenses include: "
                "(a) Room rent up to 1% of sum insured per day for general ward; "
                "(b) ICU charges up to 2% of sum insured per day; "
                "(c) Surgeon, consultant, anaesthetist fees; "
                "(d) Nursing charges, OT charges, diagnostics; "
                "(e) Medicines and consumables during hospitalization; "
                "(f) Pre-hospitalization expenses: 30 days prior; "
                "(g) Post-hospitalization expenses: 60 days after discharge. "
                "All claims subject to sum insured limit and applicable sub-limits."
            ),
        },
        {
            "id": "hosp_cov_002", "clause_type": CLAUSE_COVERAGE, "claim_type": CLAIM_HOSPITALIZATION,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 3.2",
            "content": (
                "Emergency Hospitalization: Emergency admissions due to accidents, acute illness, "
                "or life-threatening conditions are covered without prior authorization. "
                "The insured must notify the TPA/insurer within 24 hours of emergency admission. "
                "Failure to notify may result in deduction of processing fees. "
                "Cashless facility available at network hospitals; "
                "reimbursement basis applicable at non-network hospitals."
            ),
        },
        # ── Hospitalization — Exclusions ──────────────────────────────────────
        {
            "id": "hosp_excl_001", "clause_type": CLAUSE_EXCLUSION, "claim_type": CLAIM_HOSPITALIZATION,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 5.1",
            "content": (
                "Hospitalization Exclusions: The policy does NOT cover: "
                "(a) Pre-existing diseases during the first 48 months of the policy (waiting period); "
                "(b) Treatment of obesity, cosmetic surgery, dental treatment (unless accidental); "
                "(c) Admission primarily for investigation and evaluation; "
                "(d) Congenital external diseases or defects; "
                "(e) Self-inflicted injuries or suicide attempts; "
                "(f) Infertility and assisted reproductive technology treatments; "
                "(g) Hospitalization due to war, nuclear risks, or terrorism; "
                "(h) Experimental or unproven treatments; "
                "(i) Drugs and alcohol abuse related conditions."
            ),
        },
        {
            "id": "hosp_excl_002", "clause_type": CLAUSE_EXCLUSION, "claim_type": CLAIM_HOSPITALIZATION,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 5.2",
            "content": (
                "Specific Disease Waiting Period Exclusions: "
                "The following conditions are excluded for the first 24 months: "
                "Cataracts, Benign Prostatic Hypertrophy, Hernia, Hydrocele, "
                "Sinusitis, Tonsils and Adenoids, Cysts, Nodules, Polyps. "
                "Joint replacement surgeries and spinal disc disorders are excluded for 48 months. "
                "All congenital diseases are excluded for 48 months. "
                "Psychiatric or mental disorders are excluded unless specifically covered under rider."
            ),
        },
        # ── Pharmacy — Coverage ───────────────────────────────────────────────
        {
            "id": "pharma_cov_001", "clause_type": CLAUSE_COVERAGE, "claim_type": CLAIM_PHARMACY,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 4.1",
            "content": (
                "Pharmacy Coverage: Outpatient Pharmacy (OPD) expenses are covered only if "
                "specifically included as an add-on/rider to the base policy. "
                "If OPD cover is included: Pharmacy bills up to Rs 5,000 per quarter or "
                "Rs 15,000 per year covered, subject to deductible. "
                "Prescription medicines from a registered medical practitioner required. "
                "Over-the-counter (OTC) medications, cosmetics, supplements are NOT covered. "
                "Chronic medication for covered conditions covered under standard OPD benefit."
            ),
        },
        {
            "id": "pharma_excl_001", "clause_type": CLAUSE_EXCLUSION, "claim_type": CLAIM_PHARMACY,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 5.3",
            "content": (
                "Pharmacy Exclusions: The following are NOT covered under pharmacy benefit: "
                "(a) Vitamins, tonics, health supplements not prescribed for specific medical condition; "
                "(b) Contraceptives and family planning products; "
                "(c) Homeopathic, Ayurvedic, Unani medicines (unless specifically included); "
                "(d) Cosmetics and beauty products; "
                "(e) Nutrition supplements and diet products; "
                "(f) Prescribed medicines for excluded conditions; "
                "(g) Medicines for weight management without medical necessity."
            ),
        },
        # ── Surgery — Coverage ────────────────────────────────────────────────
        {
            "id": "surgery_cov_001", "clause_type": CLAUSE_COVERAGE, "claim_type": CLAIM_SURGERY,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 3.3",
            "content": (
                "Surgical Coverage: Medically necessary surgeries are covered subject to sum insured. "
                "Covered surgical expenses include: surgeon's fees, assistant surgeon fees, "
                "anaesthesiologist fees, OT charges, post-operative care. "
                "Day-care surgeries (requiring less than 24 hours hospitalization) are covered "
                "for procedures listed in the Day Care Treatment Annexure (200+ procedures listed). "
                "Planned surgeries require pre-authorization from TPA at least 3 days in advance. "
                "Robotic surgeries covered only at network empanelled hospitals."
            ),
        },
        {
            "id": "surgery_excl_001", "clause_type": CLAUSE_EXCLUSION, "claim_type": CLAIM_SURGERY,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 5.4",
            "content": (
                "Surgical Exclusions: The following surgeries are NOT covered: "
                "(a) Cosmetic or aesthetic surgery (nose job, breast augmentation, liposuction); "
                "(b) Circumcision unless medically necessary; "
                "(c) Gender reassignment surgery; "
                "(d) Experimental surgeries not approved by medical council; "
                "(e) Weight loss surgery unless BMI > 40 with associated comorbidities; "
                "(f) Dental surgery except due to accident; "
                "(g) Refractive error correction (LASIK) surgery."
            ),
        },
        # ── Lab Tests — Coverage ──────────────────────────────────────────────
        {
            "id": "lab_cov_001", "clause_type": CLAUSE_COVERAGE, "claim_type": CLAIM_LAB,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 4.2",
            "content": (
                "Diagnostic Tests Coverage: "
                "During Hospitalization: All diagnostics ordered by treating doctor are covered. "
                "Pre-hospitalization: Diagnostic tests done within 30 days before admission "
                "related to the illness are covered. "
                "Post-hospitalization: Follow-up tests within 60 days are covered. "
                "OPD Diagnostics (if rider included): Blood tests, X-ray, ECG covered up to "
                "Rs 2,000 per quarter with valid prescription from a registered doctor. "
                "PET scan, MRI, CT scan require pre-authorization."
            ),
        },
        # ── Coverage Limits ───────────────────────────────────────────────────
        {
            "id": "limits_001", "clause_type": CLAUSE_LIMIT,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 6.1",
            "content": (
                "Sub-Limits and Coverage Caps: "
                "• Room rent: 1% of sum insured per day (general ward); 2% for ICU "
                "• Cataract surgery: Rs 40,000 per eye, max Rs 80,000 per policy year "
                "• Organ transplant: 25% of sum insured or Rs 5 lakh, whichever is lower "
                "• Ambulance charges: Rs 2,000 per hospitalization "
                "• Ayush treatment: Rs 25,000 per hospitalization "
                "• Domiciliary treatment: Up to 10% of sum insured, max 15 days "
                "• Maternity (if included): Rs 50,000 for normal delivery; Rs 75,000 for C-section "
                "• Daily cash benefit (if rider): Rs 500 per day, max 30 days per year."
            ),
        },
        {
            "id": "limits_002", "clause_type": CLAUSE_LIMIT,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 6.2",
            "content": (
                "Deductible and Co-payment: "
                "• Standard policies: No co-payment for insured below 60 years "
                "• Senior citizen policies: 20% co-payment on all admissible claims "
                "• Voluntary deductible: Policyholder may choose deductible of Rs 5,000–50,000 "
                "  for premium discount; deductible applies per claim "
                "• Network hospital claims: No deductible if cashless facility used "
                "• Non-network hospitals: Additional 10% deductible on total claim amount."
            ),
        },
        # ── Pre-authorization ─────────────────────────────────────────────────
        {
            "id": "preauth_001", "clause_type": CLAUSE_PREAUTH,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 7.1",
            "content": (
                "Pre-Authorization Requirements: "
                "MANDATORY pre-authorization required for: "
                "(a) Planned surgeries — must apply 72 hours before admission; "
                "(b) Joint replacement and spine surgeries; "
                "(c) Organ transplants; "
                "(d) Bariatric surgery; "
                "(e) Bone marrow transplants; "
                "(f) Chemotherapy and radiation therapy; "
                "(g) Any admission planned > 5 days duration. "
                "Pre-auth application through: TPA portal, mobile app, or toll-free number. "
                "TPA will respond within 4 hours for emergency, 24 hours for planned. "
                "Emergency admissions: Notify within 24 hours of admission."
            ),
        },
        # ── Fraud Indicators ──────────────────────────────────────────────────
        {
            "id": "fraud_001", "clause_type": CLAUSE_FRAUD,
            "policy_name": "Anti-Fraud Guidelines", "section": "Fraud Detection",
            "content": (
                "Common Insurance Fraud Indicators — Hospitalization Claims: "
                "RED FLAGS that indicate potential fraud: "
                "• Admission within 3 months of policy inception (may indicate pre-existing condition fraud) "
                "• Multiple hospitalizations at same hospital within short intervals "
                "• Bill amounts just below pre-authorization threshold "
                "• Diagnosis inconsistent with lab results or treatment prescribed "
                "• Hospital not empanelled but billing at network rates "
                "• Identical admission-discharge dates for multiple patients from same household "
                "• Unusually high room rent claims at obscure hospitals "
                "• Cash payment receipts from hospitals that have POS machines "
                "• Doctor signatures appearing on multiple unrelated claim documents."
            ),
        },
        {
            "id": "fraud_002", "clause_type": CLAUSE_FRAUD,
            "policy_name": "Anti-Fraud Guidelines", "section": "Fraud Detection",
            "content": (
                "Common Insurance Fraud Indicators — Pharmacy Claims: "
                "• Pharmacy bills without valid doctor prescription "
                "• Same prescription used multiple times for reimbursement "
                "• Bills for medicines of excluded conditions "
                "• Unusually large quantities of controlled substances "
                "• Bills from pharmacies not registered with State Drug Authority "
                "• Prescription and bill dates inconsistent "
                "• Prescription written after hospitalization for pre-admission medicines "
                "• Generic medicines billed at branded price levels. "
                "INVESTIGATION REQUIRED if: claim > Rs 50,000, multiple claims within 6 months, "
                "or inconsistencies between hospital records and submitted bills."
            ),
        },
        {
            "id": "fraud_003", "clause_type": CLAUSE_FRAUD,
            "policy_name": "Anti-Fraud Guidelines", "section": "Fraud Detection",
            "content": (
                "High-Value Claim Red Flags (> Rs 1 Lakh): "
                "• Verify hospital registration with state medical authority "
                "• Cross-check treating doctor NMC/MCI registration number "
                "• Validate diagnosis with discharge summary and lab reports "
                "• Check for policy inception date vs claim admission date gap "
                "• Verify patient presence via CCTV records if suspicious "
                "• Obtain original prescription and treatment records "
                "• Bank account fraud: verify account belongs to patient/hospital "
                "• Multiple insurer check: verify not claiming same event with other insurers. "
                "All claims > Rs 2 lakh mandatorily routed for field investigation."
            ),
        },
        # ── Waiting Periods ───────────────────────────────────────────────────
        {
            "id": "wait_001", "clause_type": CLAUSE_WAITPERIOD,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 8.1",
            "content": (
                "Waiting Period Schedule: "
                "• Initial waiting period: 30 days from policy inception for all illnesses "
                "  (EXCEPT accidents — covered from Day 1) "
                "• Pre-existing diseases (PED): 48 months (4 years) waiting period "
                "• Specific disease waiting periods: "
                "  - Hernia, Hydrocele, Fistula, Piles: 24 months "
                "  - Cataract, Calculus: 24 months "
                "  - Knee/Hip replacement: 48 months "
                "  - Maternity benefit: 36 months (if included) "
                "  - Psychiatric conditions: 36 months "
                "• Note: Waiting periods are waived on portability from another policy "
                "  if continuous coverage without break is maintained."
            ),
        },
        # ── Reimbursement Rules ───────────────────────────────────────────────
        {
            "id": "reimb_001", "clause_type": CLAUSE_REIMBURSEMENT,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 9.1",
            "content": (
                "Reimbursement Process: "
                "1. Submit claim within 30 days of discharge (hardship cases: 90 days). "
                "2. Required documents: "
                "   • Completed claim form (signed by insured and treating doctor) "
                "   • Original hospital bills and receipts "
                "   • Original discharge summary "
                "   • All diagnostic reports and prescriptions "
                "   • Doctor's certificate and case sheet "
                "   • KYC documents (Aadhaar/PAN of insured) "
                "   • Cancelled cheque for NEFT payment "
                "3. TPA processes within 30 days of receiving complete documents. "
                "4. Partial/deficient claims: TPA sends query letter within 7 days. "
                "5. Dispute resolution: Grievance cell → IRDAI Ombudsman (30 days)."
            ),
        },
        {
            "id": "reimb_002", "clause_type": CLAUSE_REIMBURSEMENT,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 9.2",
            "content": (
                "Claim Calculation — Admissible Amount: "
                "Admissible Amount = (Actual Expenses) MINUS (Deductibles) MINUS (Sub-limit excess) "
                "MINUS (Co-payment, if applicable) MINUS (Excluded items). "
                "Key deductions applied: "
                "• Room rent excess: If insured's room rent exceeds eligible limit, "
                "  all associated costs are proportionately reduced "
                "• Consumables: Rs 200 per day deducted if not on approved consumables list "
                "• Attendant charges: Rs 500 per day maximum "
                "• Telephone, TV, food charges: NOT admissible "
                "• Administration charges: Up to 2% of total bill, max Rs 2,000 "
                "Minimum claim amount: Rs 1,000 (smaller claims not processed)."
            ),
        },
        # ── Definitions ───────────────────────────────────────────────────────
        {
            "id": "def_hospitalization", "clause_type": CLAUSE_DEFINITION,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 2.1",
            "content": (
                "Definition — Hospitalization: "
                "Hospitalization means admission to a hospital for a minimum period of 24 consecutive "
                "in-patient care hours EXCEPT for specified day-care treatments. "
                "Hospital means: an institution licensed by appropriate authority having minimum "
                "10 in-patient beds (5 beds in Class C towns/rural areas), qualified nursing staff "
                "24 hours, qualified doctor(s) available 24 hours, fully equipped operation theatre "
                "(except for day-care hospitals), and maintaining daily case records. "
                "Nursing Home / Day Care Centre: Registered facility with minimum 5 beds for "
                "procedures not requiring 24-hour hospitalization."
            ),
        },
        {
            "id": "def_preexisting", "clause_type": CLAUSE_DEFINITION,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 2.2",
            "content": (
                "Definition — Pre-Existing Disease (PED): "
                "Any condition, ailment, injury, or disease that was diagnosed, existed, or "
                "was symptomatic within 48 months prior to the first health insurance policy "
                "being taken by the insured. "
                "IRDAI Standard Definition: 'Any condition, ailment or injury or related condition(s) "
                "for which you had signs or symptoms, and/or were diagnosed, and/or received medical "
                "advice/treatment within 48 months to the prior to the first policy issued by insurer.' "
                "Note: On portability, PED waiver from previous insurer is transferable "
                "if continuous coverage maintained without gap."
            ),
        },
        # ── Network Hospital ──────────────────────────────────────────────────
        {
            "id": "network_001", "clause_type": CLAUSE_COVERAGE,
            "policy_name": "Standard Mediclaim Policy", "section": "Section 10.1",
            "content": (
                "Network Hospital Benefits: "
                "Cashless facility is available ONLY at TPA-empanelled network hospitals. "
                "Benefits of network hospitals: "
                "• No upfront payment required (except deductible/co-payment) "
                "• No additional deductible for using network hospitals "
                "• TPA pre-authorization handled directly between hospital and TPA "
                "• Discharge processed smoothly without financial burden on patient. "
                "If admitted to NON-NETWORK hospital: "
                "• Pay all expenses upfront "
                "• Submit reimbursement claim within 30 days of discharge "
                "• 10% additional deductible on admissible claim amount applies. "
                "Find network hospitals: TPA website, mobile app, or helpline 1800-XXX-XXXX."
            ),
        },
    ]


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE-LEVEL SINGLETON
# ══════════════════════════════════════════════════════════════════════════════

insurance_rag = InsuranceRAGPipeline()


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE DEMO
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.rag.insurance_rag
    """
    import os
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")

    print("Seeding insurance knowledge base...")
    seeded = await insurance_rag.seed_knowledge_base()
    print(f"Seeded {seeded} items\n")

    total = await insurance_rag.count()
    print(f"Total documents in collection: {total}\n")

    result = await insurance_rag.retrieve_for_claim_validation(
        claim_type="Hospitalization",
        claim_description="5-day admission for dengue fever treatment",
        amount=45000.0,
    )
    print("=== Claim Validation Retrieval ===")
    print(f"Found {result.total_found} chunks")
    print(result.build_policy_context_block()[:800])

    print("\n=== Exclusion Retrieval ===")
    excl = await insurance_rag.retrieve_exclusions("Hospitalization")
    for c in excl.chunks[:2]:
        print(f"[{c.similarity:.0%}] {c.content[:200]}")


if __name__ == "__main__":
    asyncio.run(_demo())

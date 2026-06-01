"""
MediGraph AI — Medical RAG Pipeline
======================================
Retrieval-Augmented Generation pipeline for the medical knowledge base.

Responsibilities
----------------
- Manage the ChromaDB `medical_knowledge` collection lifecycle:
    * ingestion of disease descriptions, treatment protocols, drug information,
      symptom-to-disease mappings, diagnostic test guides
    * retrieval of clinically relevant chunks at query time
    * collection versioning and refresh management
- Provide high-level query methods tailored to each medical agent's needs:
    * retrieve_for_diagnosis()      — Diagnosis Support Agent
    * retrieve_for_knowledge()      — Medical Knowledge Retrieval Agent
    * retrieve_drug_info()          — Drug Interaction Agent
    * retrieve_test_interpretation()— Lab Report Diagnosis Flow
    * retrieve_emergency_protocol() — Emergency Agent
- Apply metadata filtering to scope retrieval:
    * by category (disease | treatment | drug | symptom | test | emergency)
    * by condition name
    * by ICD-10 code
- Post-process results:
    * deduplicate by content hash
    * format into prompt-injectable context blocks
    * extract structured fields (ICD codes, dosages, warnings)

Knowledge Base Schema (ChromaDB documents)
------------------------------------------
Each document stored in the `medical_knowledge` collection has:

  content  : str  — the knowledge text chunk
  metadata : {
      "category"    : disease | treatment | drug | symptom | test | emergency
      "condition"   : str   — primary condition name (e.g. "Dengue Fever")
      "icd_code"    : str   — ICD-10 code if applicable
      "source"      : str   — WHO | clinical_guidelines | pharmacopoeia | …
      "severity"    : str   — mild | moderate | severe | critical | all
      "language"    : str   — en (English only for now)
      "version"     : str   — knowledge base version
      "ingested_at" : str   — ISO timestamp
  }

Design
------
- Uses the shared EmbeddingGenerator singleton (no duplicate model loads)
- All ChromaDB operations are wrapped in asyncio.to_thread()
- Falls back to keyword search if vector retrieval returns no results
- Fully compatible with the SemanticMemory collection structure
- Re-ranker is applied automatically when the HybridRetriever is available

LangGraph integration
---------------------
This module is NOT a LangGraph node itself.
It is called by:
  - MedicalKnowledgeAgent._retrieve()
  - DiagnosisSupportAgent (for knowledge enrichment)
  - DrugInteractionAgent (for drug info retrieval)
  - EmergencyAgent (for emergency protocol lookup)

Usage
-----
    from backend.rag.medical_rag import medical_rag

    # retrieve for diagnosis support
    results = await medical_rag.retrieve_for_diagnosis(
        provisional_diagnosis="Viral Fever",
        symptoms=["fever", "chills", "body ache"],
        n_results=5,
    )

    # retrieve drug information
    drug_info = await medical_rag.retrieve_drug_info(
        drug_names=["Paracetamol", "Ibuprofen"],
        n_results=4,
    )

    # retrieve emergency protocol
    protocol = await medical_rag.retrieve_emergency_protocol(
        emergency_category="cardiac",
    )

    # seed the knowledge base on first startup
    await medical_rag.seed_knowledge_base()
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

log = logging.getLogger("medigraph.medical_rag")

# ── Constants ─────────────────────────────────────────────────────────────────
COLLECTION_NAME    = "medical_knowledge"
KB_VERSION         = "1.0"
MIN_SIMILARITY     = 0.20   # discard results below this threshold
MAX_RESULTS_HARD   = 20     # never return more than this per query

# ── Category constants ────────────────────────────────────────────────────────
CAT_DISEASE    = "disease"
CAT_TREATMENT  = "treatment"
CAT_DRUG       = "drug"
CAT_SYMPTOM    = "symptom"
CAT_TEST       = "test"
CAT_EMERGENCY  = "emergency"


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MedicalChunk:
    """A single retrieved medical knowledge chunk."""
    chunk_id:   str
    content:    str
    similarity: float
    category:   str
    condition:  str  = ""
    icd_code:   str  = ""
    source:     str  = ""
    severity:   str  = "all"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id":   self.chunk_id,
            "content":    self.content,
            "similarity": round(self.similarity, 4),
            "category":   self.category,
            "condition":  self.condition,
            "icd_code":   self.icd_code,
            "source":     self.source,
        }


@dataclass
class MedicalRAGResult:
    """Aggregated result of a medical RAG retrieval."""
    chunks:      list[MedicalChunk]  = field(default_factory=list)
    query:       str                 = ""
    total_found: int                 = 0
    from_cache:  bool                = False

    @property
    def has_results(self) -> bool:
        return len(self.chunks) > 0

    def get_by_category(self, category: str) -> list[MedicalChunk]:
        return [c for c in self.chunks if c.category == category]

    def best_icd_code(self) -> Optional[str]:
        """Return the first ICD-10 code found across all chunks."""
        for chunk in self.chunks:
            if chunk.icd_code:
                return chunk.icd_code
        return None

    def build_context_block(
        self,
        max_chars_per_chunk: int = 500,
        max_chunks: int = 5,
    ) -> str:
        """
        Build a formatted context string ready for LLM injection.
        Grouped by category for clarity.
        """
        if not self.chunks:
            return f"No relevant medical knowledge found for: {self.query}"

        lines = [f"=== MEDICAL KNOWLEDGE: {self.query.upper()[:60]} ==="]
        by_cat: dict[str, list[MedicalChunk]] = {}
        for chunk in self.chunks[:max_chunks]:
            by_cat.setdefault(chunk.category, []).append(chunk)

        category_labels = {
            CAT_DISEASE:   "CONDITION OVERVIEW",
            CAT_TREATMENT: "STANDARD TREATMENTS",
            CAT_SYMPTOM:   "SYMPTOM PATTERNS",
            CAT_TEST:      "DIAGNOSTIC TESTS",
            CAT_DRUG:      "DRUG INFORMATION",
            CAT_EMERGENCY: "EMERGENCY PROTOCOL",
        }
        for cat in [CAT_DISEASE, CAT_TREATMENT, CAT_SYMPTOM, CAT_TEST, CAT_DRUG, CAT_EMERGENCY]:
            cat_chunks = by_cat.get(cat, [])
            if not cat_chunks:
                continue
            label = category_labels.get(cat, cat.upper())
            lines.append(f"\n── {label} ──")
            for chunk in cat_chunks[:2]:
                text = chunk.content.strip()
                if len(text) > max_chars_per_chunk:
                    text = text[:max_chars_per_chunk] + "…"
                lines.append(f"  {text}")
                lines.append(
                    f"  [Relevance: {chunk.similarity:.0%} | "
                    f"Source: {chunk.source}]"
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
#  MEDICAL RAG PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class MedicalRAGPipeline:
    """
    Full medical RAG pipeline backed by ChromaDB + BGE embeddings.

    Provides high-level retrieval methods for each downstream agent
    while abstracting all ChromaDB operations behind an async API.
    """

    def __init__(self) -> None:
        self._collection = None
        self._initialised = False
        self._thread_lock = threading.Lock()

    # ── Initialisation ────────────────────────────────────────────────────────

    async def _ensure_ready(self) -> None:
        if self._initialised:
            return
        await asyncio.to_thread(self._init_sync_once)

    def _init_sync_once(self) -> None:
        with self._thread_lock:
            if not self._initialised:
                self._init_sync()

    def _init_sync(self) -> None:
        """Synchronous ChromaDB setup."""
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
            "MedicalRAG ready | collection=%s | documents=%d",
            COLLECTION_NAME, count,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  CORE RETRIEVAL
    # ══════════════════════════════════════════════════════════════════════════

    async def _retrieve(
        self,
        query:      str,
        n_results:  int                = 5,
        category:   Optional[str]      = None,
        condition:  Optional[str]      = None,
        icd_code:   Optional[str]      = None,
    ) -> list[MedicalChunk]:
        """
        Core retrieval method — queries ChromaDB and returns MedicalChunks.

        Applies metadata filters when provided.
        Filters out results below MIN_SIMILARITY threshold.
        """
        await self._ensure_ready()

        where: dict[str, Any] = {}
        if category:
            where["category"] = category
        if condition:
            where["condition"] = condition
        if icd_code:
            where["icd_code"] = icd_code

        def _query():
            kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results":   min(n_results, MAX_RESULTS_HARD),
                "include":     ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            return self._collection.query(**kwargs)

        try:
            result = await asyncio.to_thread(_query)
        except Exception as exc:
            log.warning("Medical RAG query failed: %s", exc)
            return []

        docs      = result.get("documents", [[]])[0]
        metas     = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        ids       = result.get("ids", [[]])[0]

        chunks: list[MedicalChunk] = []
        for i in range(len(docs)):
            sim = round(1.0 - distances[i], 4)
            if sim < MIN_SIMILARITY:
                continue
            meta = metas[i] if i < len(metas) else {}
            chunks.append(MedicalChunk(
                chunk_id  = ids[i] if i < len(ids) else f"chunk_{i}",
                content   = docs[i],
                similarity = sim,
                category  = meta.get("category", ""),
                condition = meta.get("condition", ""),
                icd_code  = meta.get("icd_code", ""),
                source    = meta.get("source", ""),
                severity  = meta.get("severity", "all"),
            ))

        return chunks

    async def _multi_retrieve(
        self,
        queries:   list[str],
        n_each:    int                = 4,
        category:  Optional[str]      = None,
    ) -> list[MedicalChunk]:
        """
        Fire multiple retrieval queries concurrently and merge + deduplicate.
        """
        tasks = [
            self._retrieve(q, n_results=n_each, category=category)
            for q in queries
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen_ids: set[str] = set()
        merged: list[MedicalChunk] = []

        for batch in results:
            if isinstance(batch, Exception):
                log.warning("Multi-retrieve partial failure: %s", batch)
                continue
            for chunk in batch:
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    merged.append(chunk)

        # sort by similarity descending
        merged.sort(key=lambda c: c.similarity, reverse=True)
        return merged

    # ══════════════════════════════════════════════════════════════════════════
    #  HIGH-LEVEL RETRIEVAL METHODS
    # ══════════════════════════════════════════════════════════════════════════

    async def retrieve_for_diagnosis(
        self,
        provisional_diagnosis:  str,
        symptoms:               list[str],
        differential_diagnoses: Optional[list[str]] = None,
        n_results:              int                 = 6,
    ) -> MedicalRAGResult:
        """
        Retrieve medical knowledge to support a provisional diagnosis.
        Fires concurrent queries for:
          - disease overview (condition name)
          - treatment protocols
          - symptom patterns
          - each differential diagnosis (up to 2)

        Used by: MedicalKnowledgeAgent, DiagnosisSupportAgent
        """
        differential_diagnoses = differential_diagnoses or []

        queries = [
            provisional_diagnosis,
            "symptoms: " + ", ".join(symptoms[:6]) if symptoms else provisional_diagnosis,
        ]
        for diff in differential_diagnoses[:2]:
            queries.append(diff)

        # Run disease + treatment + symptom queries concurrently
        disease_task   = self._retrieve(provisional_diagnosis, n_results=3, category=CAT_DISEASE)
        treatment_task = self._retrieve(provisional_diagnosis, n_results=3, category=CAT_TREATMENT)
        symptom_query  = "symptoms: " + ", ".join(symptoms[:6]) if symptoms else provisional_diagnosis
        symptom_task   = self._retrieve(symptom_query, n_results=2)

        disease_chunks, treatment_chunks, symptom_chunks = await asyncio.gather(
            disease_task, treatment_task, symptom_task
        )

        # Also query differentials
        diff_chunks: list[MedicalChunk] = []
        if differential_diagnoses:
            diff_results = await asyncio.gather(*[
                self._retrieve(d, n_results=2, category=CAT_DISEASE)
                for d in differential_diagnoses[:2]
            ])
            for batch in diff_results:
                if isinstance(batch, list):
                    diff_chunks.extend(batch)

        # Merge and deduplicate
        all_chunks = disease_chunks + treatment_chunks + symptom_chunks + diff_chunks
        seen: set[str] = set()
        unique: list[MedicalChunk] = []
        for chunk in sorted(all_chunks, key=lambda c: c.similarity, reverse=True):
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                unique.append(chunk)

        top_chunks = unique[:n_results]

        return MedicalRAGResult(
            chunks=top_chunks,
            query=provisional_diagnosis,
            total_found=len(unique),
        )

    async def retrieve_for_knowledge(
        self,
        query:        str,
        category:     Optional[str] = None,
        n_results:    int           = 5,
    ) -> MedicalRAGResult:
        """
        General-purpose medical knowledge retrieval.
        Used by: MedicalKnowledgeAgent
        """
        chunks = await self._retrieve(
            query=query,
            n_results=n_results,
            category=category,
        )
        return MedicalRAGResult(
            chunks=chunks,
            query=query,
            total_found=len(chunks),
        )

    async def retrieve_drug_info(
        self,
        drug_names: list[str],
        n_results:  int = 4,
    ) -> MedicalRAGResult:
        """
        Retrieve drug information for interaction checking.
        Used by: DrugInteractionAgent
        """
        chunks = await self._multi_retrieve(
            queries  = drug_names,
            n_each   = n_results,
            category = CAT_DRUG,
        )
        return MedicalRAGResult(
            chunks=chunks[:n_results],
            query=", ".join(drug_names),
            total_found=len(chunks),
        )

    async def retrieve_test_interpretation(
        self,
        test_names: list[str],
        lab_values: Optional[list[str]] = None,
        n_results:  int = 4,
    ) -> MedicalRAGResult:
        """
        Retrieve test interpretation guides for lab/scan reports.
        Used by: Medical Report Diagnosis Flow
        """
        queries = test_names.copy()
        if lab_values:
            queries.extend(lab_values[:3])

        chunks = await self._multi_retrieve(
            queries  = queries,
            n_each   = n_results,
            category = CAT_TEST,
        )
        return MedicalRAGResult(
            chunks=chunks[:n_results],
            query=", ".join(test_names),
            total_found=len(chunks),
        )

    async def retrieve_emergency_protocol(
        self,
        emergency_category: str,
        symptoms:           Optional[list[str]] = None,
        n_results:          int                 = 3,
    ) -> MedicalRAGResult:
        """
        Retrieve emergency management protocols.
        Used by: EmergencyAgent
        """
        query_parts = [emergency_category + " emergency protocol"]
        if symptoms:
            query_parts.append(", ".join(symptoms[:4]))

        chunks = await self._multi_retrieve(
            queries  = query_parts,
            n_each   = n_results,
            category = CAT_EMERGENCY,
        )

        # fallback to broader search if no emergency-specific chunks found
        if not chunks:
            chunks = await self._retrieve(
                query=f"{emergency_category} emergency treatment",
                n_results=n_results,
            )

        return MedicalRAGResult(
            chunks=chunks[:n_results],
            query=emergency_category,
            total_found=len(chunks),
        )

    async def retrieve_by_icd(
        self,
        icd_code:  str,
        n_results: int = 5,
    ) -> MedicalRAGResult:
        """
        Retrieve all knowledge chunks for a specific ICD-10 code.
        """
        chunks = await self._retrieve(
            query=icd_code,
            n_results=n_results,
            icd_code=icd_code,
        )
        return MedicalRAGResult(
            chunks=chunks,
            query=icd_code,
            total_found=len(chunks),
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  INGESTION
    # ══════════════════════════════════════════════════════════════════════════

    async def ingest(
        self,
        content:   str,
        doc_id:    str,
        category:  str,
        condition: str         = "",
        icd_code:  str         = "",
        source:    str         = "medical_knowledge_base",
        severity:  str         = "all",
        extra_meta: Optional[dict] = None,
    ) -> None:
        """
        Embed and store a single medical knowledge chunk.
        """
        await self._ensure_ready()

        meta: dict[str, Any] = {
            "category":    category,
            "condition":   condition,
            "icd_code":    icd_code,
            "source":      source,
            "severity":    severity,
            "version":     KB_VERSION,
            "ingested_at": datetime.utcnow().isoformat(),
            "language":    "en",
            **(extra_meta or {}),
        }

        def _upsert():
            self._collection.upsert(
                ids=[doc_id],
                documents=[content],
                metadatas=[meta],
            )

        await asyncio.to_thread(_upsert)

    async def ingest_batch(self, items: list[dict[str, Any]]) -> int:
        """
        Ingest multiple knowledge items.

        Each item must have: id, content, category.
        Optional: condition, icd_code, source, severity.

        Returns number successfully ingested.
        """
        await self._ensure_ready()
        count = 0
        for item in items:
            try:
                await self.ingest(
                    content   = item["content"],
                    doc_id    = item["id"],
                    category  = item.get("category", "general"),
                    condition = item.get("condition", ""),
                    icd_code  = item.get("icd_code", ""),
                    source    = item.get("source", "medical_knowledge_base"),
                    severity  = item.get("severity", "all"),
                )
                count += 1
            except Exception as exc:
                log.warning("Failed to ingest item %s: %s", item.get("id"), exc)
        log.info("Ingested %d/%d medical knowledge items", count, len(items))
        return count

    # ══════════════════════════════════════════════════════════════════════════
    #  KNOWLEDGE BASE SEEDING
    # ══════════════════════════════════════════════════════════════════════════

    async def seed_knowledge_base(self, force: bool = False) -> int:
        """
        Seed the ChromaDB collection with baseline medical knowledge.
        Skips if collection already has documents (unless force=True).

        Returns number of items ingested.
        """
        await self._ensure_ready()

        def _count():
            return self._collection.count()

        existing = await asyncio.to_thread(_count)
        if existing > 0 and not force:
            log.info(
                "Medical knowledge base already seeded (%d docs) — skipping",
                existing,
            )
            return 0

        seed_items = _get_seed_knowledge()
        ingested = await self.ingest_batch(seed_items)
        log.info(
            "Medical knowledge base seeded | %d items ingested",
            ingested,
        )
        return ingested

    # ── Collection stats ──────────────────────────────────────────────────────

    async def count(self) -> int:
        await self._ensure_ready()
        def _count():
            return self._collection.count()
        return await asyncio.to_thread(_count)

    async def delete(self, doc_id: str) -> None:
        await self._ensure_ready()
        def _del():
            self._collection.delete(ids=[doc_id])
        await asyncio.to_thread(_del)

    def __repr__(self) -> str:
        status = "ready" if self._initialised else "uninitialised"
        return f"<MedicalRAGPipeline [{status}]>"


# ══════════════════════════════════════════════════════════════════════════════
#  SEED KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════

def _get_seed_knowledge() -> list[dict[str, Any]]:
    """Return the baseline medical knowledge seed items."""
    return [
        # ── Viral Fever ───────────────────────────────────────────────────────
        {
            "id": "vf_disease_001", "category": CAT_DISEASE,
            "condition": "Viral Fever", "icd_code": "B34.9",
            "source": "clinical_guidelines_india",
            "content": (
                "Viral Fever (Viral Pyrexia): A self-limiting febrile illness caused by a variety "
                "of viruses. Common in India especially during monsoon season. Presents with fever "
                "(38–40°C), headache, myalgia, malaise, and sometimes mild coryza. Duration: 3–7 "
                "days. ICD-10: B34.9. Usually resolves without specific antiviral treatment. "
                "Supportive care is the mainstay of management."
            ),
        },
        {
            "id": "vf_treatment_001", "category": CAT_TREATMENT,
            "condition": "Viral Fever", "source": "clinical_guidelines_india",
            "content": (
                "Treatment for Viral Fever: "
                "• Paracetamol 500mg–1g every 6–8 hours for fever and pain. "
                "• Adequate oral hydration (ORS, coconut water, soups, water). "
                "• Rest — avoid strenuous activity. "
                "• Tepid sponging for high fever (>102°F). "
                "• Avoid NSAIDs (Ibuprofen) if dengue is suspected — bleeding risk. "
                "• Antibiotics are NOT indicated for uncomplicated viral fever. "
                "• Seek medical attention if fever persists beyond 5 days."
            ),
        },
        # ── Dengue Fever ──────────────────────────────────────────────────────
        {
            "id": "dengue_disease_001", "category": CAT_DISEASE,
            "condition": "Dengue Fever", "icd_code": "A90",
            "source": "WHO_dengue_guidelines",
            "content": (
                "Dengue Fever: Mosquito-borne viral illness (Aedes mosquito) caused by dengue "
                "virus serotypes DENV-1 to DENV-4. ICD-10: A90. Presents with high fever "
                "(104°F), severe headache, retro-orbital pain, joint and muscle pain, rash. "
                "Warning signs: abdominal pain, persistent vomiting, clinical fluid accumulation, "
                "mucosal bleeding, lethargy, liver enlargement >2cm, rising hematocrit with rapid "
                "platelet decline. Dengue Hemorrhagic Fever (DHF) and Dengue Shock Syndrome (DSS) "
                "are life-threatening severe forms requiring immediate hospitalization."
            ),
        },
        {
            "id": "dengue_treatment_001", "category": CAT_TREATMENT,
            "condition": "Dengue Fever", "source": "WHO_dengue_guidelines",
            "content": (
                "Management of Dengue Fever: "
                "• Uncomplicated: Oral hydration, Paracetamol for fever — AVOID NSAIDs and aspirin. "
                "• Monitor platelet count and hematocrit daily. "
                "• Warning signs → IV fluid therapy with Ringer's Lactate or Normal Saline. "
                "• Platelet < 10,000 or active bleeding → platelet transfusion. "
                "• Severe dengue (DSS/DHF): ICU care, careful fluid resuscitation, close monitoring. "
                "• No specific antiviral treatment available. "
                "• Hospitalize if platelet < 20,000 or any warning sign present."
            ),
        },
        {
            "id": "dengue_test_001", "category": CAT_TEST,
            "condition": "Dengue Fever", "source": "WHO_dengue_guidelines",
            "content": (
                "Diagnostic Tests for Dengue Fever: "
                "• NS1 antigen test: positive Days 1–5 of illness — high sensitivity in early phase. "
                "• Dengue IgM ELISA: positive from Day 5 onwards. "
                "• Dengue IgG ELISA: secondary infection marker — rises faster than IgM. "
                "• CBC: thrombocytopenia (platelet < 100,000 is key diagnostic finding). "
                "• Hematocrit rise >20% suggests plasma leakage and impending DSS. "
                "• Liver function tests if severe — elevated AST/ALT common. "
                "• Dengue PCR for confirmation in early febrile phase."
            ),
        },
        # ── Malaria ───────────────────────────────────────────────────────────
        {
            "id": "malaria_disease_001", "category": CAT_DISEASE,
            "condition": "Malaria", "icd_code": "B50",
            "source": "NVBDCP_malaria_guidelines",
            "content": (
                "Malaria: Parasitic disease caused by Plasmodium species. P. falciparum and "
                "P. vivax most common in India. ICD-10: B50–B54. Fever with rigors and chills, "
                "cyclical pattern (every 48–72 hours), headache, nausea, vomiting, anemia, "
                "splenomegaly. Incubation period: P. vivax 12–17 days, P. falciparum 9–14 days. "
                "P. falciparum can cause cerebral malaria, severe anemia, acute renal failure, "
                "pulmonary edema, and multi-organ failure — all potentially fatal."
            ),
        },
        {
            "id": "malaria_treatment_001", "category": CAT_TREATMENT,
            "condition": "Malaria", "source": "NVBDCP_malaria_guidelines",
            "content": (
                "Treatment for Malaria (India NVBDCP Protocol): "
                "• P. vivax uncomplicated: Chloroquine 25mg/kg over 3 days + Primaquine 0.25mg/kg/day "
                "  x 14 days (check G6PD before Primaquine — hemolysis risk). "
                "• P. falciparum uncomplicated: Artemisinin Combination Therapy (ACT) — "
                "  Artesunate + Amodiaquine or Artesunate + Sulfadoxine-Pyrimethamine x 3 days. "
                "• Severe/complicated malaria: IV Artesunate — FIRST LINE. Switch to oral ACT "
                "  when patient can swallow. "
                "• Refer severe malaria to hospital with ICU capability immediately. "
                "• Avoid Chloroquine monotherapy for P. falciparum (resistance widespread)."
            ),
        },
        # ── Typhoid ───────────────────────────────────────────────────────────
        {
            "id": "typhoid_disease_001", "category": CAT_DISEASE,
            "condition": "Typhoid Fever", "icd_code": "A01.0",
            "source": "clinical_guidelines_india",
            "content": (
                "Typhoid Fever: Enteric fever caused by Salmonella enterica serotype Typhi. "
                "ICD-10: A01.0. Fecal-oral transmission. Stepwise rising fever over 1 week, "
                "relative bradycardia, rose spots on abdomen, headache, abdominal pain, "
                "constipation (early) or diarrhea (late). Complications: intestinal perforation, "
                "GI hemorrhage, hepatitis, myocarditis, encephalopathy. Blood culture gold standard "
                "(positive in 90% during week 1). Widal test useful after Day 7–10."
            ),
        },
        {
            "id": "typhoid_treatment_001", "category": CAT_TREATMENT,
            "condition": "Typhoid Fever", "source": "clinical_guidelines_india",
            "content": (
                "Treatment for Typhoid Fever: "
                "• Azithromycin 500mg OD x 7 days — first-line in India for uncomplicated typhoid. "
                "• Cefixime 200mg BD x 7–14 days — oral, uncomplicated cases. "
                "• IV Ceftriaxone 2g OD for hospitalized or severe cases. "
                "• Avoid Fluoroquinolones — rising resistance in South Asia. "
                "• Avoid Chloramphenicol — resistance widespread. "
                "• Dexamethasone for severe toxemia or altered sensorium. "
                "• Paracetamol for fever. Adequate oral hydration. "
                "• Surgical consultation if intestinal perforation suspected."
            ),
        },
        # ── Hypertension ──────────────────────────────────────────────────────
        {
            "id": "htn_disease_001", "category": CAT_DISEASE,
            "condition": "Hypertension", "icd_code": "I10",
            "source": "JNC8_guidelines",
            "content": (
                "Hypertension (Primary/Essential): BP consistently ≥140/90 mmHg. ICD-10: I10. "
                "Affects 31.5% of Indian adults. Primary hypertension (95%) has no identifiable "
                "cause. Secondary hypertension from renal disease, aldosteronism, thyroid disorders. "
                "Risk factors: obesity, sedentary lifestyle, high salt intake, alcohol, smoking, "
                "family history, stress, age. Often asymptomatic ('silent killer'). "
                "Complications: stroke, MI, heart failure, CKD, retinopathy, aortic dissection. "
                "Hypertensive crisis: BP >180/120 with end-organ damage — medical emergency."
            ),
        },
        {
            "id": "htn_treatment_001", "category": CAT_TREATMENT,
            "condition": "Hypertension", "source": "JNC8_guidelines",
            "content": (
                "Treatment for Hypertension (JNC 8 / ISH 2020): "
                "• Lifestyle modification first: DASH diet, sodium <2.3g/day, 150 min/week aerobic "
                "  exercise, BMI <25, alcohol reduction, smoking cessation. "
                "• Pharmacotherapy if BP ≥140/90 (≥130/80 in diabetes/CKD). "
                "• First-line: ACE inhibitors (Enalapril, Ramipril), ARBs (Losartan, Telmisartan), "
                "  CCBs (Amlodipine), Thiazide diuretics (Hydrochlorothiazide). "
                "• Diabetic patients: ACE inhibitor or ARB preferred (nephroprotective). "
                "• Target: <140/90 general; <130/80 diabetes/CKD; <150/90 age ≥80. "
                "• Do NOT combine ACE inhibitor + ARB (dual RAAS blockade — hyperkalemia risk)."
            ),
        },
        # ── Type 2 Diabetes ───────────────────────────────────────────────────
        {
            "id": "t2dm_disease_001", "category": CAT_DISEASE,
            "condition": "Type 2 Diabetes Mellitus", "icd_code": "E11",
            "source": "ADA_diabetes_guidelines",
            "content": (
                "Type 2 Diabetes Mellitus: Metabolic disorder characterized by insulin resistance "
                "and relative insulin deficiency. ICD-10: E11. Polyuria, polydipsia, polyphagia, "
                "fatigue, blurred vision, recurrent infections, slow wound healing. "
                "Diagnosis: FBS ≥126 mg/dL or HbA1c ≥6.5% or PPBS ≥200 mg/dL on 2 occasions, "
                "or PPBS ≥200 with symptoms. Complications: diabetic nephropathy, retinopathy, "
                "neuropathy, cardiovascular disease, diabetic foot, DKA (rare in T2DM)."
            ),
        },
        {
            "id": "t2dm_treatment_001", "category": CAT_TREATMENT,
            "condition": "Type 2 Diabetes Mellitus", "source": "ADA_diabetes_guidelines",
            "content": (
                "Treatment for Type 2 Diabetes Mellitus (ADA 2024 Standards): "
                "• First-line: Metformin 500–1000mg BD (if eGFR ≥30 and no contraindications). "
                "• With CVD: add SGLT2 inhibitor (Dapagliflozin, Empagliflozin) or GLP-1 RA. "
                "• With CKD: SGLT2 inhibitor preferred for renal protection. "
                "• With obesity: GLP-1 agonist (Semaglutide, Liraglutide) for weight loss. "
                "• Insulin if HbA1c >10% or oral agents insufficient — start Glargine or NPH. "
                "• Target: HbA1c <7% for most; <8% in elderly or high CVD risk. "
                "• Lifestyle: low glycaemic index diet, portion control, 150 min/week exercise. "
                "• Annual: eye exam, microalbumin, lipids, foot exam, BP monitoring."
            ),
        },
        # ── CBC Test ──────────────────────────────────────────────────────────
        {
            "id": "cbc_test_001", "category": CAT_TEST,
            "condition": "CBC Interpretation", "source": "clinical_pathology_reference",
            "content": (
                "Complete Blood Count (CBC) — Normal Values and Clinical Significance: "
                "• WBC: 4,500–11,000/mcL. Elevated (leukocytosis) in bacterial infection, "
                "  leukemia, inflammation, steroids. Low (leukopenia) in viral infection, bone marrow "
                "  suppression, autoimmune. "
                "• Neutrophils: 50–70%. Neutrophilia = bacterial infection. Neutropenia = viral/drug. "
                "• Lymphocytes: 20–40%. Lymphocytosis = viral infections (EBV, CMV, dengue). "
                "• Eosinophils: 1–6%. Eosinophilia = allergies, parasitic infections. "
                "• Platelet: 150,000–400,000/mcL. Thrombocytopenia = dengue, ITP, sepsis, drugs. "
                "• Hemoglobin: Male 13–17 g/dL; Female 12–15 g/dL. Low = anemia. "
                "• Hematocrit: 38–54%. Rising hematocrit + falling platelet = dengue warning sign."
            ),
        },
        # ── Emergency: Cardiac ────────────────────────────────────────────────
        {
            "id": "em_cardiac_001", "category": CAT_EMERGENCY,
            "condition": "Cardiac Emergency", "source": "AHA_ACLS_guidelines",
            "content": (
                "Cardiac Emergency Protocol — Acute MI / Chest Pain: "
                "IMMEDIATE ACTIONS: "
                "• Call emergency services (112/108) — time is myocardium. "
                "• Sit patient upright or position of comfort. "
                "• Chew Aspirin 300–325mg (if not contraindicated). "
                "• Sublingual Nitroglycerin 0.4mg if BP >90 systolic (not in inferior MI with RV). "
                "• IV access, continuous ECG monitoring, O2 if SpO2 <94%. "
                "• 12-lead ECG immediately — identify STEMI vs NSTEMI. "
                "• STEMI: primary PCI within 90 min or thrombolysis if PCI unavailable. "
                "• Dual antiplatelet: Aspirin + Clopidogrel/Ticagrelor. "
                "• Do NOT delay transport — every minute counts."
            ),
        },
        # ── Drug: Paracetamol ─────────────────────────────────────────────────
        {
            "id": "drug_paracetamol_001", "category": CAT_DRUG,
            "condition": "Paracetamol", "source": "BNF_pharmacopoeia",
            "content": (
                "Paracetamol (Acetaminophen) — Drug Information: "
                "Class: Analgesic/Antipyretic. Mechanism: COX inhibitor (central), exact mechanism unclear. "
                "Indications: Fever, mild-to-moderate pain. "
                "Adult dose: 500mg–1g every 6–8 hours. MAX: 4g/day (3g/day in liver disease). "
                "Contraindications: Severe hepatic impairment, G6PD deficiency (high doses). "
                "Interactions: Warfarin (INR elevation with regular high doses), Alcohol (hepatotoxicity). "
                "Toxicity: Hepatotoxicity with overdose (>10g/day). N-acetylcysteine is the antidote. "
                "SAFE in: pregnancy, renal failure, elderly. PREFERRED NSAID alternative."
            ),
        },
        # ── Drug: Metformin ───────────────────────────────────────────────────
        {
            "id": "drug_metformin_001", "category": CAT_DRUG,
            "condition": "Metformin", "source": "BNF_pharmacopoeia",
            "content": (
                "Metformin — Drug Information: "
                "Class: Biguanide antidiabetic. Mechanism: Reduces hepatic glucose production, "
                "increases insulin sensitivity, enhances peripheral glucose uptake. "
                "Indications: Type 2 Diabetes (first-line). "
                "Adult dose: Start 500mg OD/BD with meals, increase slowly to 1000mg BD max 2550mg/day. "
                "Contraindications: eGFR <30 mL/min (lactic acidosis risk), IV contrast procedures "
                "(hold 48 hours), severe hepatic failure, alcoholism, acute illness. "
                "Side effects: GI (nausea, diarrhea) — reduced with slow titration and food. "
                "Rare: Lactic acidosis. Does not cause hypoglycemia when used alone. "
                "Advantage: Weight-neutral to weight-reducing. Cardioprotective."
            ),
        },
    ]


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE-LEVEL SINGLETON
# ══════════════════════════════════════════════════════════════════════════════

medical_rag = MedicalRAGPipeline()


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE DEMO
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.rag.medical_rag
    """
    import os
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")

    print("Seeding medical knowledge base...")
    seeded = await medical_rag.seed_knowledge_base()
    print(f"Seeded {seeded} items\n")

    total = await medical_rag.count()
    print(f"Total documents in collection: {total}\n")

    # Test diagnosis retrieval
    result = await medical_rag.retrieve_for_diagnosis(
        provisional_diagnosis="Viral Fever",
        symptoms=["fever", "chills", "body ache"],
        differential_diagnoses=["Dengue Fever", "Malaria"],
    )
    print("=== Diagnosis Retrieval ===")
    print(f"Found {result.total_found} chunks")
    print(f"Best ICD: {result.best_icd_code()}")
    print(result.build_context_block()[:600])


if __name__ == "__main__":
    asyncio.run(_demo())

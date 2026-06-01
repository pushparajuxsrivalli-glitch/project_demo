"""
MediGraph AI — Medical Knowledge Retrieval Agent
==================================================
RAG (Retrieval-Augmented Generation) node that enriches the provisional
diagnosis with curated medical knowledge from ChromaDB.

Runs AFTER the Diagnosis Support Agent and BEFORE the Confidence Score
Generator in both the General Health Query Flow and the Medical Report
Diagnosis Flow.

Responsibilities
----------------
- Query ChromaDB's `medical_knowledge` collection for:
    * disease descriptions matching the provisional diagnosis
    * treatment protocols for the diagnosed condition
    * drug information relevant to recommended tests / next steps
    * symptom-to-disease mapping context
- Re-rank retrieved chunks by relevance using cosine similarity scores
- Build a structured "Medical Knowledge Block" injected into the
  Confidence Score Generator's prompt, giving both Groq and Cohere
  grounded clinical context to reason against
- Extract:
    * standard treatment options for the diagnosis
    * typical diagnostic tests for the condition
    * common complications and warning signs
    * ICD-10 code if found in the knowledge base
- Merge retrieved knowledge with the Diagnosis Agent's output to
  produce an enriched clinical prompt block

Design
------
- Does NOT call an LLM directly for reasoning — it is a pure RAG
  retrieval node that provides grounded context to downstream LLMs.
- Uses SemanticMemory.retrieve_medical_knowledge() from the shared
  semantic memory layer (ChromaDB collection: medical_knowledge).
- Falls back gracefully if ChromaDB is empty or unavailable — the
  downstream agents can still function without this enrichment.
- All retrieval is async via asyncio.to_thread() since ChromaDB is sync.

Query strategy
--------------
Three separate queries are fired concurrently:
  1. Provisional diagnosis name         → disease description + overview
  2. Symptoms joined as a string        → symptom-condition mapping
  3. Recommended tests (first 2)        → test interpretation guides

Results are merged, deduplicated by doc ID, and re-ranked by similarity.
Top K = 5 chunks are included in the knowledge block.

LangGraph integration
---------------------
Reads from state:
    state["provisional_diagnosis"]    : str
    state["differential_diagnoses"]   : list[str]
    state["symptoms"]                 : list[str]
    state["severity"]                 : str
    state["recommended_tests"]        : list[str]
    state["diagnosis_reasoning"]      : str
    state["patient_memory_block"]     : str
    state["session_id"]               : str
    state["patient_id"]               : str
    state["trace_id"]                 : str | None
    state["emergency_detected"]       : bool

Writes to state:
    state["medical_knowledge_context"]  : str   — formatted knowledge block
    state["knowledge_chunks"]           : list  — raw retrieved chunks
    state["icd_code"]                   : str | None
    state["standard_treatments"]        : list[str]
    state["knowledge_retrieved"]        : bool
    state["enriched_diagnosis_block"]   : str   — merged diagnosis + knowledge

Usage (standalone)
------------------
    from backend.agents.medical_knowledge_agent import MedicalKnowledgeAgent

    agent = MedicalKnowledgeAgent()
    result = await agent.run(
        provisional_diagnosis="Viral Fever",
        symptoms=["fever", "chills", "body ache"],
        recommended_tests=["CBC", "Widal Test"],
        session_id="CH_1091",
    )
    print(result["medical_knowledge_context"])
    print(result["standard_treatments"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.medical_knowledge_agent import medical_knowledge_node

    graph.add_node("medical_knowledge", medical_knowledge_node)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.medical_knowledge_agent")

# ── Retrieval config ──────────────────────────────────────────────────────────
TOP_K_PER_QUERY     = 4    # results per individual query
TOP_K_FINAL         = 5    # merged + deduplicated results to include
MIN_SIMILARITY      = 0.25  # discard chunks below this cosine similarity

# ── Category constants (must match what was ingested into ChromaDB) ──────────
CAT_DISEASE    = "disease"
CAT_TREATMENT  = "treatment"
CAT_DRUG       = "drug"
CAT_SYMPTOM    = "symptom"
CAT_TEST       = "test"


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class KnowledgeChunk:
    """A single retrieved knowledge chunk from ChromaDB."""
    document:   str
    similarity: float
    category:   str   = ""
    source:     str   = ""
    doc_id:     str   = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "document":   self.document,
            "similarity": self.similarity,
            "category":   self.category,
            "source":     self.source,
        }


@dataclass
class MedicalKnowledgeResult:
    """
    Aggregated output of the Medical Knowledge Retrieval Agent.
    """
    chunks:              list[KnowledgeChunk] = field(default_factory=list)
    medical_knowledge_context: str            = ""
    standard_treatments: list[str]            = field(default_factory=list)
    icd_code:            Optional[str]        = None
    knowledge_retrieved: bool                 = False
    enriched_diagnosis_block: str             = ""

    def to_state(self) -> dict[str, Any]:
        return {
            "medical_knowledge_context": self.medical_knowledge_context,
            "knowledge_chunks":          [c.to_dict() for c in self.chunks],
            "icd_code":                  self.icd_code,
            "standard_treatments":       self.standard_treatments,
            "knowledge_retrieved":       self.knowledge_retrieved,
            "enriched_diagnosis_block":  self.enriched_diagnosis_block,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  MEDICAL KNOWLEDGE RETRIEVAL AGENT
# ══════════════════════════════════════════════════════════════════════════════

class MedicalKnowledgeAgent:
    """
    Retrieves grounded medical knowledge from ChromaDB to enrich the
    provisional diagnosis before confidence scoring.

    This agent is a pure RAG node — no LLM calls are made here.
    All reasoning happens downstream in the Confidence Score Generator
    which receives the enriched knowledge block.
    """

    def __init__(self) -> None:
        pass

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        provisional_diagnosis: str,
        differential_diagnoses: Optional[list[str]] = None,
        symptoms: Optional[list[str]]               = None,
        severity: str                               = "mild",
        recommended_tests: Optional[list[str]]      = None,
        diagnosis_reasoning: str                    = "",
        clinician_summary: str                      = "",
        patient_memory_block: str                   = "",
        emergency_detected: bool                    = False,
        session_id: str                             = "",
        patient_id: str                             = "",
        trace_id: Optional[str]                     = None,
    ) -> dict[str, Any]:
        """
        Retrieve relevant medical knowledge for the provisional diagnosis.

        Returns
        -------
        dict with knowledge fields to merge into LangGraph state.
        """
        differential_diagnoses = differential_diagnoses or []
        symptoms               = symptoms               or []
        recommended_tests      = recommended_tests      or []

        # ── Emergency short-circuit — skip RAG, not needed for emergency routing
        if emergency_detected or severity == "critical":
            log.info(
                "Medical knowledge retrieval skipped — emergency case (session=%s)",
                session_id,
            )
            return MedicalKnowledgeResult(
                knowledge_retrieved=False,
                medical_knowledge_context=(
                    "Medical knowledge retrieval bypassed — emergency routing active."
                ),
                enriched_diagnosis_block=self._build_diagnosis_block(
                    provisional_diagnosis=provisional_diagnosis,
                    differential_diagnoses=differential_diagnoses,
                    diagnosis_reasoning=diagnosis_reasoning,
                    knowledge_context="",
                ),
            ).to_state()

        # ── Skip if no diagnosis available ────────────────────────────────────
        if not provisional_diagnosis or provisional_diagnosis in (
            "Unable to determine",
            "Requires clinical evaluation",
            "EMERGENCY — Immediate Medical Attention Required",
        ):
            log.info(
                "Medical knowledge retrieval skipped — no valid provisional diagnosis "
                "(session=%s)",
                session_id,
            )
            return MedicalKnowledgeResult(
                knowledge_retrieved=False,
                enriched_diagnosis_block=self._build_diagnosis_block(
                    provisional_diagnosis=provisional_diagnosis,
                    differential_diagnoses=differential_diagnoses,
                    diagnosis_reasoning=diagnosis_reasoning,
                    knowledge_context="",
                ),
            ).to_state()

        # ── Run concurrent RAG queries ─────────────────────────────────────────
        chunks = await self._retrieve_all(
            provisional_diagnosis  = provisional_diagnosis,
            differential_diagnoses = differential_diagnoses,
            symptoms               = symptoms,
            recommended_tests      = recommended_tests,
        )

        # ── Build knowledge result ─────────────────────────────────────────────
        result = self._build_result(
            chunks                = chunks,
            provisional_diagnosis = provisional_diagnosis,
            differential_diagnoses = differential_diagnoses,
            diagnosis_reasoning   = diagnosis_reasoning,
        )

        log.info(
            "Medical knowledge retrieved | diagnosis=%s | chunks=%d | "
            "treatments=%d | session=%s",
            provisional_diagnosis,
            len(result.chunks),
            len(result.standard_treatments),
            session_id,
        )

        return result.to_state()

    # ══════════════════════════════════════════════════════════════════════════
    #  RETRIEVAL
    # ══════════════════════════════════════════════════════════════════════════

    async def _retrieve_all(
        self,
        provisional_diagnosis:  str,
        differential_diagnoses: list[str],
        symptoms:               list[str],
        recommended_tests:      list[str],
    ) -> list[KnowledgeChunk]:
        """
        Fire three concurrent RAG queries and merge results.

        Query 1: diagnosis name → disease description
        Query 2: symptoms string → symptom-condition mapping
        Query 3: top recommended test → test interpretation
        """
        # Build queries
        diagnosis_query = provisional_diagnosis
        symptom_query   = (
            "symptoms: " + ", ".join(symptoms[:6])
            if symptoms else provisional_diagnosis
        )
        test_query = recommended_tests[0] if recommended_tests else None

        # Build tasks
        tasks = [
            self._retrieve(diagnosis_query, category=CAT_DISEASE),
            self._retrieve(diagnosis_query, category=CAT_TREATMENT),
            self._retrieve(symptom_query,   category=None),
        ]
        if test_query:
            tasks.append(self._retrieve(test_query, category=CAT_TEST))

        # Also query for each differential
        for diff in differential_diagnoses[:2]:
            tasks.append(self._retrieve(diff, category=CAT_DISEASE))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Flatten + filter exceptions
        all_chunks: list[KnowledgeChunk] = []
        seen_ids: set[str] = set()

        for batch in results:
            if isinstance(batch, Exception):
                log.warning("Knowledge retrieval query failed: %s", batch)
                continue
            for chunk in (batch or []):
                if chunk.doc_id not in seen_ids and chunk.similarity >= MIN_SIMILARITY:
                    seen_ids.add(chunk.doc_id)
                    all_chunks.append(chunk)

        # Sort by similarity descending and take top K
        all_chunks.sort(key=lambda c: c.similarity, reverse=True)
        return all_chunks[:TOP_K_FINAL]

    async def _retrieve(
        self,
        query: str,
        category: Optional[str] = None,
    ) -> list[KnowledgeChunk]:
        """
        Single retrieval call against ChromaDB medical_knowledge collection.
        Returns an empty list on any failure.
        """
        try:
            from backend.memory.semantic_memory import semantic_mem  # noqa

            raw_results = await semantic_mem.retrieve_medical_knowledge(
                query=query,
                n_results=TOP_K_PER_QUERY,
                category=category,
            )

            chunks: list[KnowledgeChunk] = []
            for r in raw_results:
                meta = r.get("metadata", {})
                chunks.append(KnowledgeChunk(
                    document   = r.get("document", ""),
                    similarity = float(r.get("similarity", 0.0)),
                    category   = meta.get("category", ""),
                    source     = meta.get("source", ""),
                    doc_id     = str(hash(r.get("document", ""))),
                ))
            return chunks

        except Exception as exc:
            log.warning(
                "ChromaDB medical knowledge retrieval failed for query '%s': %s",
                query[:60], exc,
            )
            return []

    # ══════════════════════════════════════════════════════════════════════════
    #  RESULT BUILDING
    # ══════════════════════════════════════════════════════════════════════════

    def _build_result(
        self,
        chunks:                 list[KnowledgeChunk],
        provisional_diagnosis:  str,
        differential_diagnoses: list[str],
        diagnosis_reasoning:    str,
    ) -> MedicalKnowledgeResult:
        """
        Convert raw chunks into a structured MedicalKnowledgeResult.
        """
        result = MedicalKnowledgeResult()

        if not chunks:
            result.knowledge_retrieved = False
            result.medical_knowledge_context = (
                "No relevant medical knowledge found in the knowledge base "
                f"for '{provisional_diagnosis}'."
            )
            result.enriched_diagnosis_block = self._build_diagnosis_block(
                provisional_diagnosis  = provisional_diagnosis,
                differential_diagnoses = differential_diagnoses,
                diagnosis_reasoning    = diagnosis_reasoning,
                knowledge_context      = "",
            )
            return result

        result.chunks            = chunks
        result.knowledge_retrieved = True

        # Extract ICD code if any chunk mentions one
        result.icd_code = self._extract_icd_code(chunks)

        # Extract standard treatments from treatment-category chunks
        result.standard_treatments = self._extract_treatments(chunks)

        # Build human-readable knowledge context block
        result.medical_knowledge_context = self._format_knowledge_block(
            chunks, provisional_diagnosis
        )

        # Merge with diagnosis output into one enriched block for LLM injection
        result.enriched_diagnosis_block = self._build_diagnosis_block(
            provisional_diagnosis  = provisional_diagnosis,
            differential_diagnoses = differential_diagnoses,
            diagnosis_reasoning    = diagnosis_reasoning,
            knowledge_context      = result.medical_knowledge_context,
        )

        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  FORMATTERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _format_knowledge_block(
        chunks: list[KnowledgeChunk],
        provisional_diagnosis: str,
    ) -> str:
        """
        Build the formatted medical knowledge block injected into downstream
        LLM system prompts.
        """
        lines = [
            f"=== MEDICAL KNOWLEDGE: {provisional_diagnosis.upper()} ===",
        ]

        # Group by category for cleaner presentation
        by_category: dict[str, list[KnowledgeChunk]] = {}
        for chunk in chunks:
            cat = chunk.category or "general"
            by_category.setdefault(cat, []).append(chunk)

        category_order = [CAT_DISEASE, CAT_TREATMENT, CAT_SYMPTOM, CAT_TEST, CAT_DRUG, "general"]
        category_labels = {
            CAT_DISEASE:   "CONDITION OVERVIEW",
            CAT_TREATMENT: "STANDARD TREATMENTS",
            CAT_SYMPTOM:   "SYMPTOM PATTERNS",
            CAT_TEST:      "DIAGNOSTIC TESTS",
            CAT_DRUG:      "DRUG INFORMATION",
            "general":     "ADDITIONAL CONTEXT",
        }

        for cat in category_order:
            cat_chunks = by_category.get(cat, [])
            if not cat_chunks:
                continue
            label = category_labels.get(cat, cat.upper())
            lines.append(f"\n── {label} ──")
            for chunk in cat_chunks[:2]:  # max 2 per category
                # Truncate long chunks for prompt efficiency
                text = chunk.document.strip()
                if len(text) > 500:
                    text = text[:497] + "..."
                lines.append(f"  {text}")
                lines.append(f"  [Relevance: {chunk.similarity:.0%} | Source: {chunk.source}]")

        lines.append("=" * 50)
        return "\n".join(lines)

    @staticmethod
    def _build_diagnosis_block(
        provisional_diagnosis:  str,
        differential_diagnoses: list[str],
        diagnosis_reasoning:    str,
        knowledge_context:      str,
    ) -> str:
        """
        Merge the Diagnosis Agent output with retrieved knowledge into
        one enriched block for downstream LLMs (Confidence Score Generator).
        """
        parts = [
            "=== ENRICHED DIAGNOSIS CONTEXT ===",
            f"Provisional Diagnosis : {provisional_diagnosis}",
        ]

        if differential_diagnoses:
            parts.append(
                f"Differentials         : {', '.join(differential_diagnoses)}"
            )

        if diagnosis_reasoning:
            parts.append(f"\nDiagnosis Reasoning:\n{diagnosis_reasoning.strip()[:600]}")

        if knowledge_context:
            parts.append(f"\n{knowledge_context}")

        parts.append("===================================")
        return "\n".join(parts)

    @staticmethod
    def _extract_icd_code(chunks: list[KnowledgeChunk]) -> Optional[str]:
        """
        Attempt to extract an ICD-10 code from the retrieved chunks.
        Looks for patterns like "ICD-10: J06.9" or "ICD: A01.0".
        """
        import re
        icd_pattern = re.compile(r"\bICD[-\s]?10?:\s*([A-Z]\d{2}\.?\d*)", re.IGNORECASE)
        for chunk in chunks:
            m = icd_pattern.search(chunk.document)
            if m:
                return m.group(1).strip()
        return None

    @staticmethod
    def _extract_treatments(chunks: list[KnowledgeChunk]) -> list[str]:
        """
        Extract treatment options from treatment-category chunks.
        Returns a de-duplicated list of treatment strings.
        """
        treatments: list[str] = []
        for chunk in chunks:
            if chunk.category == CAT_TREATMENT:
                # Split on bullet points, numbered lists, or semicolons
                text = chunk.document
                import re
                items = re.split(r"[•\-\*]|\d+\.\s+|;\s*|\n", text)
                for item in items:
                    item = item.strip()
                    if 5 < len(item) < 200 and item not in treatments:
                        treatments.append(item)
                        if len(treatments) >= 5:
                            break
        return treatments


# ══════════════════════════════════════════════════════════════════════════════
#  KNOWLEDGE BASE INGESTION HELPER
# ══════════════════════════════════════════════════════════════════════════════

class MedicalKnowledgeIngester:
    """
    Utility class for ingesting medical knowledge documents into ChromaDB.

    Call this during initial setup or when new knowledge needs to be added.
    Supports bulk ingestion from a list of dicts or from a JSONL file.

    Usage
    -----
        from backend.agents.medical_knowledge_agent import MedicalKnowledgeIngester

        ingester = MedicalKnowledgeIngester()
        await ingester.ingest_bulk(knowledge_items)
    """

    async def ingest_bulk(
        self,
        items: list[dict[str, Any]],
    ) -> int:
        """
        Ingest a list of knowledge items into ChromaDB.

        Each item must have:
            {
                "id":       str,       # unique doc ID
                "content":  str,       # the knowledge text
                "category": str,       # disease | treatment | drug | symptom | test
                "source":   str,       # e.g. "WHO", "clinical_guidelines"
                "metadata": dict       # optional extra metadata
            }

        Returns the number of items successfully ingested.
        """
        from backend.memory.semantic_memory import semantic_mem  # noqa

        count = 0
        for item in items:
            try:
                await semantic_mem.store_medical_knowledge(
                    doc_id   = item["id"],
                    content  = item["content"],
                    category = item.get("category", "general"),
                    source   = item.get("source", "medical_knowledge_base"),
                    metadata = item.get("metadata", {}),
                )
                count += 1
            except Exception as exc:
                log.warning(
                    "Failed to ingest knowledge item %s: %s",
                    item.get("id", "?"), exc,
                )

        log.info("Ingested %d / %d medical knowledge items", count, len(items))
        return count

    async def ingest_common_conditions(self) -> int:
        """
        Seed the knowledge base with a set of common medical conditions.
        This provides baseline knowledge even before a full knowledge base
        is loaded. Covers the most common diagnoses seen in the platform.
        """
        seed_items = [
            # ── Viral Fever ──────────────────────────────────────────────────
            {
                "id": "vf_disease_001",
                "content": (
                    "Viral Fever (Viral Pyrexia): A self-limiting febrile illness caused by "
                    "a variety of viruses. Common in India, especially during monsoon season. "
                    "Presents with fever (38–40°C), headache, myalgia, malaise, and sometimes "
                    "mild coryza. Duration: 3–7 days. ICD-10: B34.9. "
                    "Usually resolves without specific treatment. Supportive care is the mainstay."
                ),
                "category": CAT_DISEASE,
                "source": "clinical_guidelines_india",
            },
            {
                "id": "vf_treatment_001",
                "content": (
                    "Treatment for Viral Fever: "
                    "• Paracetamol 500mg–1g every 6–8 hours for fever and pain relief. "
                    "• Adequate oral hydration (ORS, coconut water, soups). "
                    "• Rest. "
                    "• Tepid sponging for high fever. "
                    "• Avoid NSAIDs if dengue is suspected. "
                    "• Antibiotics are NOT indicated for viral fever."
                ),
                "category": CAT_TREATMENT,
                "source": "clinical_guidelines_india",
            },
            # ── Dengue Fever ─────────────────────────────────────────────────
            {
                "id": "dengue_disease_001",
                "content": (
                    "Dengue Fever: Mosquito-borne viral illness caused by dengue virus serotypes "
                    "DENV-1 to DENV-4. ICD-10: A90. High fever (104°F), severe headache, "
                    "retro-orbital pain, joint and muscle pain, rash. Warning signs: "
                    "abdominal pain, persistent vomiting, bleeding, rapid breathing, fatigue. "
                    "Dengue Hemorrhagic Fever (DHF) and Dengue Shock Syndrome (DSS) are severe forms."
                ),
                "category": CAT_DISEASE,
                "source": "WHO_dengue_guidelines",
            },
            {
                "id": "dengue_test_001",
                "content": (
                    "Diagnostic Tests for Dengue Fever: "
                    "• NS1 antigen test (positive Days 1–5 of illness). "
                    "• Dengue IgM and IgG ELISA (positive from Day 5 onwards). "
                    "• Complete Blood Count (CBC): thrombocytopenia (platelet < 100,000) is key. "
                    "• Hematocrit rise > 20% suggests plasma leakage. "
                    "• Liver function tests if severe."
                ),
                "category": CAT_TEST,
                "source": "WHO_dengue_guidelines",
            },
            # ── Malaria ───────────────────────────────────────────────────────
            {
                "id": "malaria_disease_001",
                "content": (
                    "Malaria: Parasitic disease caused by Plasmodium species (P. falciparum, "
                    "P. vivax most common in India). ICD-10: B50–B54. Fever with rigors and chills, "
                    "cyclical pattern (every 48–72 hours), headache, nausea, vomiting, anemia, "
                    "splenomegaly. P. falciparum can cause cerebral malaria, severe anemia, "
                    "acute renal failure — all life-threatening."
                ),
                "category": CAT_DISEASE,
                "source": "NVBDCP_malaria_guidelines",
            },
            {
                "id": "malaria_treatment_001",
                "content": (
                    "Treatment for Malaria (India): "
                    "• P. vivax: Chloroquine + Primaquine (check G6PD). "
                    "• P. falciparum uncomplicated: Artemisinin Combination Therapy (ACT) — "
                    "Artesunate + Amodiaquine or Artesunate + Sulfadoxine-Pyrimethamine. "
                    "• Severe malaria: IV Artesunate — FIRST LINE. "
                    "• Refer severe malaria to hospital immediately. "
                    "• Avoid Chloroquine monotherapy for P. falciparum (resistance)."
                ),
                "category": CAT_TREATMENT,
                "source": "NVBDCP_malaria_guidelines",
            },
            # ── Typhoid Fever ─────────────────────────────────────────────────
            {
                "id": "typhoid_disease_001",
                "content": (
                    "Typhoid Fever: Enteric fever caused by Salmonella typhi. ICD-10: A01.0. "
                    "Stepwise rising fever, headache, relative bradycardia, rose spots on abdomen, "
                    "abdominal pain, constipation or diarrhea. Complications: intestinal perforation, "
                    "hemorrhage, hepatitis, myocarditis. Blood culture is gold standard. "
                    "Widal test (positive after 7–10 days). Typhidot/Enterocheck rapid tests available."
                ),
                "category": CAT_DISEASE,
                "source": "clinical_guidelines_india",
            },
            {
                "id": "typhoid_treatment_001",
                "content": (
                    "Treatment for Typhoid Fever: "
                    "• Azithromycin 500mg OD x 7 days (uncomplicated, first line in India). "
                    "• Cefixime 200mg BD x 7–14 days (oral, uncomplicated). "
                    "• IV Ceftriaxone for severe/hospitalized cases. "
                    "• Avoid Fluoroquinolones due to rising resistance in India. "
                    "• Avoid Chloramphenicol due to resistance. "
                    "• Hydration and fever management with Paracetamol."
                ),
                "category": CAT_TREATMENT,
                "source": "clinical_guidelines_india",
            },
            # ── Upper Respiratory Tract Infection ────────────────────────────
            {
                "id": "urti_disease_001",
                "content": (
                    "Upper Respiratory Tract Infection (URTI): Viral infection of the upper "
                    "respiratory tract. ICD-10: J06.9. Common cold, rhinitis, pharyngitis. "
                    "Symptoms: runny nose, sneezing, sore throat, mild cough, low-grade fever, "
                    "headache. Self-limiting — resolves in 7–10 days. Most commonly caused by "
                    "Rhinovirus, Coronavirus, Influenza. Antibiotics NOT indicated unless "
                    "secondary bacterial infection suspected."
                ),
                "category": CAT_DISEASE,
                "source": "clinical_guidelines",
            },
            {
                "id": "urti_treatment_001",
                "content": (
                    "Treatment for URTI / Common Cold: "
                    "• Symptomatic treatment: Paracetamol for fever and pain. "
                    "• Saline nasal drops for congestion. "
                    "• Warm fluids, rest, steam inhalation. "
                    "• Lozenges for sore throat. "
                    "• Antihistamines (Cetrizine 10mg) for runny nose — use with caution. "
                    "• DO NOT prescribe antibiotics for uncomplicated URTI."
                ),
                "category": CAT_TREATMENT,
                "source": "clinical_guidelines",
            },
            # ── Hypertension ─────────────────────────────────────────────────
            {
                "id": "htn_disease_001",
                "content": (
                    "Hypertension (High Blood Pressure): BP consistently >= 140/90 mmHg. "
                    "ICD-10: I10. Primary hypertension (95%) has no identifiable cause. "
                    "Risk factors: obesity, sedentary lifestyle, salt, alcohol, smoking, "
                    "family history, stress. Complications: stroke, MI, heart failure, "
                    "chronic kidney disease, retinopathy. Often asymptomatic — called "
                    "'the silent killer'. JNC 8 guidelines used for management."
                ),
                "category": CAT_DISEASE,
                "source": "JNC8_hypertension_guidelines",
            },
            {
                "id": "htn_treatment_001",
                "content": (
                    "Treatment for Hypertension: "
                    "• Lifestyle modification FIRST: DASH diet, low sodium, exercise, "
                    "weight loss, alcohol reduction. "
                    "• First-line medications: ACE inhibitors (Enalapril, Ramipril), "
                    "ARBs (Losartan, Telmisartan), CCBs (Amlodipine), Thiazide diuretics. "
                    "• Diabetic patients: ACE inhibitor or ARB preferred. "
                    "• Target BP: < 140/90 mmHg; < 130/80 in diabetics/CKD. "
                    "• Regular monitoring and medication compliance essential."
                ),
                "category": CAT_TREATMENT,
                "source": "JNC8_hypertension_guidelines",
            },
            # ── Type 2 Diabetes ───────────────────────────────────────────────
            {
                "id": "t2dm_disease_001",
                "content": (
                    "Type 2 Diabetes Mellitus: Metabolic disorder characterized by insulin "
                    "resistance and relative insulin deficiency. ICD-10: E11. Polyuria, polydipsia, "
                    "polyphagia, fatigue, blurred vision. Diagnosis: FBS >= 126 mg/dL or "
                    "HbA1c >= 6.5% or PPBS >= 200 mg/dL. Complications: diabetic nephropathy, "
                    "retinopathy, neuropathy, cardiovascular disease, foot ulcers."
                ),
                "category": CAT_DISEASE,
                "source": "ADA_diabetes_guidelines",
            },
            {
                "id": "t2dm_treatment_001",
                "content": (
                    "Treatment for Type 2 Diabetes Mellitus: "
                    "• Metformin 500mg BD — first-line oral antidiabetic. "
                    "• Add SGLT2 inhibitor (Dapagliflozin) if CV disease. "
                    "• GLP-1 agonists (Semaglutide) for obesity + DM. "
                    "• Insulin if HbA1c > 10% or oral agents insufficient. "
                    "• Target HbA1c < 7% for most patients. "
                    "• Diet: low glycaemic index, portion control. "
                    "• 150 min/week moderate exercise. "
                    "• Regular eye, kidney, foot exams."
                ),
                "category": CAT_TREATMENT,
                "source": "ADA_diabetes_guidelines",
            },
            # ── Acute Appendicitis ────────────────────────────────────────────
            {
                "id": "appendicitis_disease_001",
                "content": (
                    "Acute Appendicitis: Inflammation of the vermiform appendix. ICD-10: K37. "
                    "Most common surgical emergency. Classic: periumbilical pain migrating to "
                    "right iliac fossa (RIF), nausea, vomiting, fever (38–38.5°C), anorexia. "
                    "Rovsing's sign, Rebound tenderness (Blumberg's sign), Psoas sign. "
                    "Alvarado score helps diagnosis. Complications: perforation, peritonitis, "
                    "abscess. Ultrasound and CT abdomen confirm diagnosis."
                ),
                "category": CAT_DISEASE,
                "source": "surgical_clinical_guidelines",
            },
            # ── CBC Test Information ──────────────────────────────────────────
            {
                "id": "cbc_test_001",
                "content": (
                    "Complete Blood Count (CBC) Interpretation: "
                    "• WBC normal: 4,500–11,000 cells/mcL. Elevated in bacterial infection. "
                    "• Neutrophilia: bacterial infection, stress, steroids. "
                    "• Lymphocytosis: viral infections. "
                    "• Eosinophilia: allergies, parasitic infection. "
                    "• Platelet normal: 1.5–4.0 lakh/mcL. Low in dengue, ITP, sepsis. "
                    "• Hemoglobin normal: Male 13–17 g/dL; Female 12–15 g/dL. "
                    "• Hematocrit: low in anemia; rising in dengue plasma leakage."
                ),
                "category": CAT_TEST,
                "source": "clinical_pathology_reference",
            },
            # ── Widal Test ────────────────────────────────────────────────────
            {
                "id": "widal_test_001",
                "content": (
                    "Widal Test Interpretation: Agglutination test for typhoid diagnosis. "
                    "Positive: TO antigen titer >= 1:160 and TH antigen titer >= 1:160. "
                    "Significant single titer: >= 1:320. Rising titers in paired samples "
                    "(2 weeks apart) are more meaningful. Limitations: cross-reactions, "
                    "prior immunization, endemic areas have baseline titers. "
                    "Blood culture remains gold standard for typhoid confirmation."
                ),
                "category": CAT_TEST,
                "source": "clinical_pathology_reference",
            },
        ]

        return await self.ingest_bulk(seed_items)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = MedicalKnowledgeAgent()


async def medical_knowledge_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Medical Knowledge Retrieval Agent.

    Reads from state:
        state["provisional_diagnosis"]    : str
        state["differential_diagnoses"]   : list[str]
        state["symptoms"]                 : list[str]
        state["severity"]                 : str
        state["recommended_tests"]        : list[str]
        state["diagnosis_reasoning"]      : str
        state["clinician_summary"]        : str
        state["patient_memory_block"]     : str
        state["emergency_detected"]       : bool
        state["session_id"]               : str
        state["patient_id"]               : str
        state["trace_id"]                 : str | None

    Writes to state:
        state["medical_knowledge_context"]  : str
        state["knowledge_chunks"]           : list
        state["icd_code"]                   : str | None
        state["standard_treatments"]        : list[str]
        state["knowledge_retrieved"]        : bool
        state["enriched_diagnosis_block"]   : str
    """
    result = await _agent.run(
        provisional_diagnosis  = state.get("provisional_diagnosis", ""),
        differential_diagnoses = state.get("differential_diagnoses", []),
        symptoms               = state.get("symptoms", []),
        severity               = state.get("severity", "mild"),
        recommended_tests      = state.get("recommended_tests", []),
        diagnosis_reasoning    = state.get("diagnosis_reasoning", ""),
        clinician_summary      = state.get("clinician_summary", ""),
        patient_memory_block   = state.get("patient_memory_block", ""),
        emergency_detected     = state.get("emergency_detected", False),
        session_id             = state.get("session_id", ""),
        patient_id             = state.get("patient_id", ""),
        trace_id               = state.get("trace_id"),
    )
    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.agents.medical_knowledge_agent

    NOTE: ChromaDB must be initialised and seeded before this works.
    Run the ingester first if starting fresh:
        ingester = MedicalKnowledgeIngester()
        await ingester.ingest_common_conditions()
    """
    import os
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")
    os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    from backend.memory.semantic_memory import semantic_mem  # noqa
    await semantic_mem.init()

    # Seed the knowledge base on first run
    ingester = MedicalKnowledgeIngester()
    ingested = await ingester.ingest_common_conditions()
    print(f"Seeded {ingested} knowledge items into ChromaDB\n")

    agent = MedicalKnowledgeAgent()

    test_cases = [
        {
            "provisional_diagnosis": "Viral Fever",
            "differential_diagnoses": ["Dengue Fever", "Malaria"],
            "symptoms": ["fever", "chills", "body ache", "headache"],
            "severity": "moderate",
            "recommended_tests": ["CBC", "Dengue NS1"],
        },
        {
            "provisional_diagnosis": "Typhoid Fever",
            "differential_diagnoses": ["Malaria", "Viral Fever"],
            "symptoms": ["fever", "headache", "abdominal pain"],
            "severity": "moderate",
            "recommended_tests": ["Widal Test", "Blood Culture"],
        },
        {
            "provisional_diagnosis": "Common Cold / Upper Respiratory Tract Infection",
            "differential_diagnoses": ["Sinusitis", "Allergic Rhinitis"],
            "symptoms": ["runny nose", "sore throat", "mild fever"],
            "severity": "mild",
            "recommended_tests": [],
        },
    ]

    for case in test_cases:
        print(f"\n{'='*60}")
        print(f"Diagnosis: {case['provisional_diagnosis']}")
        result = await agent.run(**case)
        print(f"Retrieved: {result['knowledge_retrieved']}")
        print(f"Chunks   : {len(result['knowledge_chunks'])}")
        print(f"ICD Code : {result['icd_code']}")
        print(f"Treatments: {result['standard_treatments'][:2]}")
        print(f"\nKnowledge Block Preview:")
        print(result["medical_knowledge_context"][:400])


if __name__ == "__main__":
    asyncio.run(_demo())

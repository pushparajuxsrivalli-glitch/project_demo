"""
MediGraph AI — Document Classifier Agent
==========================================
Third node in the Shared Document Intelligence Pipeline.
Runs after the OCR Agent.

Responsibilities
----------------
- Classify the document type from the raw OCR text using a two-layer approach:
    1. Keyword heuristic layer  (fast, zero-latency, catches obvious types)
    2. Groq LLM layer           (handles ambiguous / multi-section documents)
- Assign one of the following document types:
    * prescription          — doctor-written medicine list, Rx
    * lab_report            — blood/urine/pathology/culture report
    * radiology_report      — X-ray, MRI, CT scan, ultrasound report
    * discharge_summary     — hospital discharge / IP summary
    * consultation_note     — outpatient consultation / doctor note
    * insurance_document    — policy, TPA letter, claim form, pre-auth
    * bill                  — hospital/pharmacy/lab invoice
    * vaccination_record    — immunization certificate or record
    * medical_certificate   — fitness certificate, sick leave letter
    * unknown               — cannot be classified
- Extract a confidence score (0.0–1.0) for the classification
- Detect the document's primary language (English / regional)
- Flag documents that are MULTI-TYPE (e.g. discharge summary containing a prescription)
- Write the classified doc_type into both LangGraph state AND the SQLite DB
  (UploadedDocument.doc_type via db_manager)
- Route the document to the correct downstream extraction agent by setting
  state["document_route"]

Position in Shared Document Pipeline
-------------------------------------
  Document Parser Agent
  → OCR Agent
      → Document Classifier Agent    ← YOU ARE HERE
      → Medical Entity Extraction Agent  (prescription / lab_report / radiology)
      → Metadata Enrichment Agent
      → Validation & Normalization Agent
      → Dynamic Routing Agent

Design
------
- Dual-layer classification: keyword rules first, LLM only for ambiguous cases
- Uses Groq llama-3.3-70b-versatile for LLM classification (fast + accurate)
- Falls back to heuristic result if LLM unavailable or call fails
- Output is strict JSON so downstream agents can parse doc_type programmatically
- The document_route field tells the Dynamic Routing Agent which extraction
  subgraph to invoke next

Document routing table
----------------------
  prescription      → prescription_extraction_node
  lab_report        → lab_report_extraction_node
  radiology_report  → radiology_extraction_node
  discharge_summary → discharge_extraction_node
  insurance_document → insurance_extraction_node
  bill              → bill_extraction_node
  consultation_note → consultation_extraction_node
  unknown / other   → generic_extraction_node

LangGraph integration
---------------------
Reads from state:
    state["raw_text"]           : str   — full OCR text from OCR Agent
    state["page_texts"]         : list[str]
    state["original_filename"]  : str
    state["ocr_method"]         : str
    state["ocr_confidence"]     : float
    state["doc_db_id"]          : int | None
    state["session_id"]         : str
    state["patient_id"]         : str
    state["trace_id"]           : str | None
    state["workflow_type"]      : str   — hint: medical vs insurance flow

Writes to state:
    state["doc_type"]           : str   — classified document type
    state["doc_type_confidence"]: float
    state["doc_is_multi_type"]  : bool
    state["secondary_doc_types"]: list[str]
    state["document_route"]     : str   — downstream routing key
    state["doc_language"]       : str
    state["classifier_reasoning"]: str
    state["classification_done"]: bool
    state["classification_output"]: dict

Usage (standalone)
------------------
    from backend.agents.document_classifier_agent import DocumentClassifierAgent

    agent = DocumentClassifierAgent()
    result = await agent.run(
        raw_text="Patient Name: Aryan Kumar\\nRx\\nTab. Paracetamol 500mg...",
        original_filename="prescription_nov.pdf",
        session_id="CH_1091",
    )
    print(result["doc_type"])           # "prescription"
    print(result["doc_type_confidence"]) # 0.97
    print(result["document_route"])      # "prescription_extraction_node"

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.document_classifier_agent import document_classifier_node

    graph.add_node("document_classifier", document_classifier_node)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.document_classifier_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.0    # deterministic classification
DEFAULT_MAX_TOKENS  = 400

# ── Minimum keyword score to skip LLM call ────────────────────────────────────
HEURISTIC_CONFIDENCE_THRESHOLD = 0.80


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT TYPE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

# Valid document types (also used for LLM output validation)
VALID_DOC_TYPES = {
    "prescription",
    "lab_report",
    "radiology_report",
    "discharge_summary",
    "consultation_note",
    "insurance_document",
    "bill",
    "vaccination_record",
    "medical_certificate",
    "unknown",
}

# Routing table: doc_type → downstream LangGraph node name
DOC_TYPE_ROUTES: dict[str, str] = {
    "prescription":       "prescription_extraction_node",
    "lab_report":         "lab_report_extraction_node",
    "radiology_report":   "radiology_extraction_node",
    "discharge_summary":  "discharge_extraction_node",
    "consultation_note":  "consultation_extraction_node",
    "insurance_document": "insurance_extraction_node",
    "bill":               "bill_extraction_node",
    "vaccination_record": "generic_extraction_node",
    "medical_certificate": "generic_extraction_node",
    "unknown":            "generic_extraction_node",
}

# Human-readable labels for logging and UI
DOC_TYPE_LABELS: dict[str, str] = {
    "prescription":       "Prescription / Rx",
    "lab_report":         "Laboratory Report",
    "radiology_report":   "Radiology / Imaging Report",
    "discharge_summary":  "Hospital Discharge Summary",
    "consultation_note":  "Consultation Note",
    "insurance_document": "Insurance Document",
    "bill":               "Medical Bill / Invoice",
    "vaccination_record": "Vaccination Record",
    "medical_certificate": "Medical Certificate",
    "unknown":            "Unknown Document",
}


# ══════════════════════════════════════════════════════════════════════════════
#  KEYWORD HEURISTIC DATABASE
# ══════════════════════════════════════════════════════════════════════════════

# Each entry: (keyword_list, doc_type, weight)
# Weight controls how strongly a keyword vote contributes to the score.
# Multiple keywords from the same type accumulate score up to 1.0.

KEYWORD_RULES: list[tuple[list[str], str, float]] = [
    # ── Prescription signals ──────────────────────────────────────────────────
    (["tab.", "cap.", "syp.", "inj.", "oint.", "drops"], "prescription", 0.30),
    (["rx", "r/x", "prescription", "prescribed by", "doctor signature"], "prescription", 0.25),
    (["twice daily", "once daily", "thrice daily", "bd", "tds", "od", "sos",
      "after food", "before food", "at bedtime", "morning", "evening"], "prescription", 0.20),
    (["mg", "ml", "mcg", "units", "tablet", "capsule", "syrup",
      "injection", "ointment", "cream", "gel", "inhaler"], "prescription", 0.15),
    (["days supply", "refill", "dispense", "pharmacy", "sig:"], "prescription", 0.25),

    # ── Lab report signals ────────────────────────────────────────────────────
    (["hemoglobin", "hematocrit", "wbc", "rbc", "platelet", "mchc", "mcv",
      "neutrophils", "lymphocytes", "eosinophils", "basophils"], "lab_report", 0.30),
    (["blood report", "complete blood count", "cbc", "lab report",
      "pathology report", "biochemistry", "clinical laboratory"], "lab_report", 0.30),
    (["serum", "plasma", "urine", "creatinine", "urea", "bilirubin",
      "sgot", "sgpt", "alt", "ast", "alkaline phosphatase"], "lab_report", 0.25),
    (["reference range", "normal range", "result", "test name", "value",
      "units", "specimen", "sample collected"], "lab_report", 0.20),
    (["hba1c", "fasting glucose", "ppbs", "fbs", "random blood sugar",
      "lipid profile", "cholesterol", "triglycerides", "hdl", "ldl"], "lab_report", 0.25),
    (["ns1 antigen", "dengue", "widal", "typhidot", "malaria antigen",
      "covid", "pcr", "culture sensitivity"], "lab_report", 0.30),
    (["thyroid", "tsh", "t3", "t4", "ft3", "ft4"], "lab_report", 0.20),

    # ── Radiology / imaging signals ───────────────────────────────────────────
    (["x-ray", "xray", "radiograph", "chest pa", "chest ap"], "radiology_report", 0.40),
    (["mri", "magnetic resonance", "ct scan", "computed tomography",
      "ultrasound", "usg", "sonography", "echocardiography", "echo"], "radiology_report", 0.40),
    (["impression:", "findings:", "radiologist", "radiological",
      "opacity", "consolidation", "effusion", "lesion", "mass"], "radiology_report", 0.25),
    (["bony", "cortex", "marrow", "soft tissue", "herniation",
      "vertebral", "disc", "fracture seen", "no fracture"], "radiology_report", 0.25),

    # ── Discharge summary signals ─────────────────────────────────────────────
    (["discharge summary", "discharge date", "date of discharge",
      "date of admission", "admission date", "ip no", "ip number"], "discharge_summary", 0.40),
    (["final diagnosis", "provisional diagnosis at admission",
      "condition at discharge", "follow up", "advice on discharge"], "discharge_summary", 0.35),
    (["ward", "bed no", "consultant", "inpatient", "hospital stay",
      "procedures performed", "surgical procedure"], "discharge_summary", 0.20),

    # ── Consultation note signals ─────────────────────────────────────────────
    (["op no", "outpatient", "opd", "consultation", "chief complaint",
      "history of present illness", "hopi", "hpi"], "consultation_note", 0.35),
    (["on examination", "o/e", "systemic examination", "general examination",
      "local examination", "clinical impression"], "consultation_note", 0.30),
    (["plan:", "advice:", "investigations advised", "follow up after",
      "review after"], "consultation_note", 0.25),

    # ── Insurance document signals ────────────────────────────────────────────
    (["policy number", "policy no", "insured name", "sum insured",
      "premium", "coverage", "claim form", "pre-authorization"], "insurance_document", 0.40),
    (["tpa", "third party administrator", "mediclaim", "health insurance",
      "cashless", "reimbursement claim", "claim id"], "insurance_document", 0.40),
    (["exclusion", "waiting period", "network hospital", "irdai",
      "insurance company", "star health", "new india", "united india",
      "hdfc ergo", "max bupa"], "insurance_document", 0.30),

    # ── Bill / invoice signals ────────────────────────────────────────────────
    (["invoice", "bill no", "bill date", "total amount", "amount due",
      "receipt no", "receipt number", "tax invoice"], "bill", 0.40),
    (["consultation charges", "room charges", "nursing charges",
      "surgery charges", "anaesthesia charges", "lab charges",
      "medicine charges", "total bill"], "bill", 0.35),
    (["gst", "cgst", "sgst", "hsn", "gstin", "discount",
      "net payable", "amount paid", "balance due"], "bill", 0.25),

    # ── Vaccination record signals ────────────────────────────────────────────
    (["vaccination", "vaccine", "immunization", "dose 1", "dose 2",
      "booster", "covishield", "covaxin", "covid-19 vaccine"], "vaccination_record", 0.45),
    (["certificate of vaccination", "lot number", "batch number",
      "next dose due", "vaccination date"], "vaccination_record", 0.40),

    # ── Medical certificate signals ───────────────────────────────────────────
    (["fitness certificate", "medical certificate", "sick leave",
      "unfit for duty", "fit to resume", "certificate of health"], "medical_certificate", 0.50),
    (["hereby certify", "this is to certify", "rest advised",
      "leave of absence", "days rest"], "medical_certificate", 0.35),
]


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ClassificationResult:
    """Output of the Document Classifier Agent."""
    doc_type:            str        = "unknown"
    doc_type_confidence: float      = 0.0
    doc_is_multi_type:   bool       = False
    secondary_doc_types: list[str]  = field(default_factory=list)
    document_route:      str        = "generic_extraction_node"
    doc_language:        str        = "english"
    classifier_reasoning: str       = ""
    heuristic_scores:    dict       = field(default_factory=dict)
    llm_used:            bool       = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_type":             self.doc_type,
            "doc_type_confidence":  round(self.doc_type_confidence, 3),
            "doc_is_multi_type":    self.doc_is_multi_type,
            "secondary_doc_types":  self.secondary_doc_types,
            "document_route":       self.document_route,
            "doc_language":         self.doc_language,
            "classifier_reasoning": self.classifier_reasoning,
            "llm_used":             self.llm_used,
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "doc_type":              self.doc_type,
            "doc_type_confidence":   self.doc_type_confidence,
            "doc_is_multi_type":     self.doc_is_multi_type,
            "secondary_doc_types":   self.secondary_doc_types,
            "document_route":        self.document_route,
            "doc_language":          self.doc_language,
            "classifier_reasoning":  self.classifier_reasoning,
            "classification_done":   True,
            "classification_output": self.to_dict(),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are a medical document classification AI for MediGraph, an enterprise healthcare platform.

You will receive the OCR-extracted text of a medical document (first 1500 characters).
Your job is to classify it into exactly one of these document types:

  prescription        — doctor-written medicine list (Rx), with drug names, dosages, instructions
  lab_report          — blood test, urine test, pathology, microbiology, biochemistry report
  radiology_report    — X-ray, MRI, CT scan, ultrasound, echocardiography report
  discharge_summary   — hospital inpatient discharge summary / IP summary
  consultation_note   — outpatient consultation / doctor's clinical note (OPD)
  insurance_document  — insurance policy, claim form, TPA letter, pre-authorization
  bill                — hospital, pharmacy, or laboratory invoice / receipt
  vaccination_record  — immunization certificate or vaccine record
  medical_certificate — fitness certificate, sick leave letter, medical certificate
  unknown             — cannot be classified with reasonable confidence

RULES:
- Choose the SINGLE most appropriate type
- If the document clearly contains sections from multiple types (e.g. discharge summary WITH embedded prescription), set is_multi_type to true and list secondary types
- Respond ONLY with valid JSON. No markdown, no preamble.

Required JSON format:
{
  "doc_type": "<one of the 10 types above>",
  "confidence": <float 0.0 to 1.0>,
  "is_multi_type": <true|false>,
  "secondary_types": ["<type>" ],
  "language": "<english|hindi|tamil|telugu|kannada|mixed|other>",
  "reasoning": "<one sentence explaining the classification>"
}"""


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT CLASSIFIER AGENT
# ══════════════════════════════════════════════════════════════════════════════

class DocumentClassifierAgent:
    """
    Dual-layer document classifier:
    1. Keyword heuristics  — fast, always runs
    2. Groq LLM            — runs only when heuristic confidence < threshold
                             or when document is ambiguous

    Classifies OCR text into one of 10 medical document types and sets
    the downstream document_route for the Dynamic Routing Agent.
    """

    def __init__(
        self,
        model:       str   = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens:  int   = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self._groq       = None

    def _get_groq(self):
        if self._groq is None:
            try:
                from groq import Groq  # noqa
                self._groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception as exc:
                log.warning("Could not init Groq client: %s", exc)
        return self._groq

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        raw_text:          str,
        original_filename: str         = "",
        ocr_method:        str         = "",
        ocr_confidence:    float       = 1.0,
        workflow_type:     str         = "medical_general",
        doc_db_id:         Optional[int] = None,
        session_id:        str         = "",
        patient_id:        str         = "",
        trace_id:          Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Classify the document from OCR text.

        Returns
        -------
        dict with classification fields to merge into LangGraph state.
        """
        if not raw_text or len(raw_text.strip()) < 20:
            log.warning(
                "DocumentClassifier: insufficient text for classification "
                "(chars=%d, session=%s)", len(raw_text), session_id,
            )
            result = ClassificationResult(
                doc_type            = "unknown",
                doc_type_confidence = 0.0,
                document_route      = "generic_extraction_node",
                classifier_reasoning = "Insufficient OCR text to classify document.",
            )
            return result.to_state()

        # ── Layer 1: Filename hint ────────────────────────────────────────────
        filename_hint = self._classify_from_filename(original_filename)

        # ── Layer 2: Keyword heuristics ───────────────────────────────────────
        heuristic_scores = self._run_keyword_heuristics(raw_text)
        best_type, best_score = self._top_heuristic(heuristic_scores)

        # Boost best_score by filename hint if they agree
        if filename_hint and filename_hint == best_type:
            best_score = min(1.0, best_score + 0.10)

        # If workflow is insurance, boost insurance_document score
        if workflow_type == "insurance_claim" and "insurance_document" in heuristic_scores:
            heuristic_scores["insurance_document"] = min(
                1.0, heuristic_scores.get("insurance_document", 0.0) + 0.15
            )
            best_type, best_score = self._top_heuristic(heuristic_scores)

        log.info(
            "Heuristic classification: %s (score=%.2f) | session=%s",
            best_type, best_score, session_id,
        )

        # ── Layer 3: LLM for ambiguous cases ─────────────────────────────────
        result: ClassificationResult
        if best_score >= HEURISTIC_CONFIDENCE_THRESHOLD:
            # High-confidence heuristic — skip LLM
            result = self._build_from_heuristic(
                best_type, best_score, heuristic_scores
            )
        else:
            # Ambiguous — call LLM
            llm_result = await self._llm_classify(raw_text[:1500])
            if llm_result:
                result = llm_result
                # If LLM and heuristic agree, boost confidence
                if llm_result.doc_type == best_type:
                    result.doc_type_confidence = min(
                        1.0, (llm_result.doc_type_confidence + best_score) / 2 + 0.10
                    )
                result.heuristic_scores = heuristic_scores
            else:
                # LLM failed — use heuristic anyway
                result = self._build_from_heuristic(
                    best_type, best_score, heuristic_scores
                )

        # ── Set document route ────────────────────────────────────────────────
        result.document_route = DOC_TYPE_ROUTES.get(
            result.doc_type, "generic_extraction_node"
        )

        # ── Detect multi-type ─────────────────────────────────────────────────
        if not result.doc_is_multi_type:
            result = self._detect_multi_type(result, heuristic_scores)

        # ── Update DB ─────────────────────────────────────────────────────────
        if doc_db_id:
            await self._update_db_doc_type(doc_db_id, result.doc_type)

        log.info(
            "Document classified | type=%s | confidence=%.2f | route=%s | "
            "multi=%s | session=%s",
            result.doc_type,
            result.doc_type_confidence,
            result.document_route,
            result.doc_is_multi_type,
            session_id,
        )

        return result.to_state()

    # ══════════════════════════════════════════════════════════════════════════
    #  KEYWORD HEURISTICS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _run_keyword_heuristics(text: str) -> dict[str, float]:
        """
        Score each document type based on keyword matches in the OCR text.
        Returns a dict of {doc_type: score} where score ∈ [0.0, 1.0].
        """
        text_lower = text.lower()
        scores: dict[str, float] = {t: 0.0 for t in VALID_DOC_TYPES}

        for keywords, doc_type, weight in KEYWORD_RULES:
            matched = sum(1 for kw in keywords if kw in text_lower)
            if matched > 0:
                # Partial credit: more matches = stronger signal, capped at weight * 3
                contribution = min(weight * matched, weight * 3)
                scores[doc_type] = min(1.0, scores[doc_type] + contribution)

        return scores

    @staticmethod
    def _top_heuristic(scores: dict[str, float]) -> tuple[str, float]:
        """Return the highest-scoring doc_type and its score."""
        if not scores:
            return "unknown", 0.0
        best = max(scores, key=lambda k: scores[k])
        return best, scores[best]

    @staticmethod
    def _classify_from_filename(filename: str) -> Optional[str]:
        """
        Attempt a quick classification from the filename alone.
        Returns a doc_type string or None.
        """
        if not filename:
            return None
        fname = filename.lower()
        if any(w in fname for w in ["prescription", "rx", "presc"]):
            return "prescription"
        if any(w in fname for w in ["lab", "report", "blood", "cbc", "widal", "dengue"]):
            return "lab_report"
        if any(w in fname for w in ["xray", "x-ray", "mri", "ct", "scan", "ultrasound", "usg", "echo"]):
            return "radiology_report"
        if any(w in fname for w in ["discharge", "summary", "ip"]):
            return "discharge_summary"
        if any(w in fname for w in ["bill", "invoice", "receipt"]):
            return "bill"
        if any(w in fname for w in ["insurance", "policy", "claim", "tpa"]):
            return "insurance_document"
        if any(w in fname for w in ["vaccine", "vaccination", "immunization"]):
            return "vaccination_record"
        return None

    # ══════════════════════════════════════════════════════════════════════════
    #  LLM CLASSIFICATION
    # ══════════════════════════════════════════════════════════════════════════

    async def _llm_classify(self, text_snippet: str) -> Optional[ClassificationResult]:
        """
        Use Groq LLM to classify the document.
        Returns None if the LLM call fails or response cannot be parsed.
        """
        groq = self._get_groq()
        if not groq:
            return None

        def _call() -> str:
            resp = groq.chat.completions.create(
                model       = self.model,
                messages    = [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": f"DOCUMENT TEXT:\n{text_snippet}"},
                ],
                temperature = self.temperature,
                max_tokens  = self.max_tokens,
            )
            return resp.choices[0].message.content.strip()

        try:
            raw = await asyncio.to_thread(_call)
        except Exception as exc:
            log.warning("LLM classification call failed: %s", exc)
            return None

        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            log.warning("Could not parse classifier JSON: %s", raw[:200])
            return None

        doc_type = parsed.get("doc_type", "unknown").lower().strip()
        if doc_type not in VALID_DOC_TYPES:
            log.warning("LLM returned unknown doc_type '%s' — using 'unknown'", doc_type)
            doc_type = "unknown"

        secondary = [
            t for t in parsed.get("secondary_types", [])
            if t in VALID_DOC_TYPES and t != doc_type
        ]

        return ClassificationResult(
            doc_type             = doc_type,
            doc_type_confidence  = float(parsed.get("confidence", 0.7)),
            doc_is_multi_type    = bool(parsed.get("is_multi_type", False)),
            secondary_doc_types  = secondary,
            doc_language         = parsed.get("language", "english"),
            classifier_reasoning = parsed.get("reasoning", ""),
            llm_used             = True,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  RESULT BUILDERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_from_heuristic(
        best_type: str,
        best_score: float,
        all_scores: dict[str, float],
    ) -> ClassificationResult:
        """Build a ClassificationResult from keyword heuristic output."""
        reasoning = (
            f"Classified as '{best_type}' based on keyword pattern analysis "
            f"(heuristic score: {best_score:.0%})."
        )
        return ClassificationResult(
            doc_type             = best_type if best_score > 0.05 else "unknown",
            doc_type_confidence  = best_score if best_score > 0.05 else 0.0,
            classifier_reasoning = reasoning,
            heuristic_scores     = all_scores,
            llm_used             = False,
        )

    @staticmethod
    def _detect_multi_type(
        result: ClassificationResult,
        heuristic_scores: dict[str, float],
    ) -> ClassificationResult:
        """
        Check if secondary document types are strongly signalled alongside
        the primary classification (score > 0.40 for a second type).
        """
        primary = result.doc_type
        secondary = [
            t for t, s in heuristic_scores.items()
            if t != primary and t != "unknown" and s >= 0.40
        ]
        if secondary:
            result.doc_is_multi_type   = True
            result.secondary_doc_types = secondary[:3]
        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  DB UPDATE
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_db_doc_type(self, doc_db_id: int, doc_type: str) -> None:
        """Write the classified doc_type back to the UploadedDocument DB row."""
        try:
            from backend.database.db_manager import db  # noqa
            await db.update_document_ocr(
                doc_db_id  = doc_db_id,
                doc_type   = doc_type,
                ocr_status = "completed",
            )
        except Exception as exc:
            log.warning("Failed to update doc_type in DB: %s", exc)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = DocumentClassifierAgent()


async def document_classifier_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Document Classifier Agent.

    Reads from state:
        state["raw_text"]           : str
        state["page_texts"]         : list[str]
        state["original_filename"]  : str
        state["ocr_method"]         : str
        state["ocr_confidence"]     : float
        state["doc_db_id"]          : int | None
        state["workflow_type"]      : str
        state["session_id"]         : str
        state["patient_id"]         : str
        state["trace_id"]           : str | None

    Writes to state:
        state["doc_type"]             : str
        state["doc_type_confidence"]  : float
        state["doc_is_multi_type"]    : bool
        state["secondary_doc_types"]  : list[str]
        state["document_route"]       : str
        state["doc_language"]         : str
        state["classifier_reasoning"] : str
        state["classification_done"]  : bool
        state["classification_output"]: dict
    """
    result = await _agent.run(
        raw_text          = state.get("raw_text", ""),
        original_filename = state.get("original_filename", ""),
        ocr_method        = state.get("ocr_method", ""),
        ocr_confidence    = state.get("ocr_confidence", 1.0),
        workflow_type     = state.get("workflow_type", "medical_general"),
        doc_db_id         = state.get("doc_db_id"),
        session_id        = state.get("session_id", ""),
        patient_id        = state.get("patient_id", ""),
        trace_id          = state.get("trace_id"),
    )
    return {**state, **result}


def document_classifier_route_selector(state: dict[str, Any]) -> str:
    """
    LangGraph conditional edge selector after document classification.
    Returns the document_route to invoke the correct extraction subgraph.

    Register as:
        graph.add_conditional_edges(
            "document_classifier",
            document_classifier_route_selector,
            {
                "prescription_extraction_node":  "prescription_extraction",
                "lab_report_extraction_node":    "lab_report_extraction",
                "radiology_extraction_node":     "radiology_extraction",
                "discharge_extraction_node":     "discharge_extraction",
                "consultation_extraction_node":  "consultation_extraction",
                "insurance_extraction_node":     "insurance_extraction",
                "bill_extraction_node":          "bill_extraction",
                "generic_extraction_node":       "generic_extraction",
            },
        )
    """
    route = state.get("document_route", "generic_extraction_node")
    log.info(
        "Document classifier routing: %s (type=%s, confidence=%.2f)",
        route,
        state.get("doc_type", "unknown"),
        state.get("doc_type_confidence", 0.0),
    )
    return route


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.agents.document_classifier_agent
    """
    agent = DocumentClassifierAgent()

    test_cases = [
        {
            "label": "Prescription",
            "raw_text": (
                "Dr. Priya Sharma MBBS\nRx\n"
                "Tab. Paracetamol 500mg - Twice daily after food x 5 days\n"
                "Cap. Amoxicillin 500mg - Thrice daily x 7 days\n"
                "Syp. Cetirizine 5ml - Once daily at bedtime\n"
                "Signature: Dr. Priya Sharma"
            ),
            "filename": "prescription_nov2024.pdf",
        },
        {
            "label": "Lab Report (CBC)",
            "raw_text": (
                "COMPLETE BLOOD COUNT\nSpecimen: Blood\nSample Collected: 12/11/2024\n"
                "Hemoglobin: 13.2 g/dL | Reference Range: 13.0 - 17.0\n"
                "WBC: 9200 cells/mcL | Reference Range: 4500 - 11000\n"
                "Platelet Count: 1.8 lakh/mcL | Reference Range: 1.5 - 4.0\n"
                "Neutrophils: 68% | Lymphocytes: 24%"
            ),
            "filename": "blood_report.pdf",
        },
        {
            "label": "Hospital Bill",
            "raw_text": (
                "APOLLO HOSPITALS\nTAX INVOICE\nBill No: INV-20241112-005\n"
                "Consultation Charges: Rs. 800\nLaboratory Charges: Rs. 1200\n"
                "Medicine Charges: Rs. 450\nTotal Amount: Rs. 2450\n"
                "CGST 9%: Rs. 220.50\nSGST 9%: Rs. 220.50\nNet Payable: Rs. 2891"
            ),
            "filename": "hospital_bill.pdf",
        },
        {
            "label": "Radiology Report",
            "raw_text": (
                "MRI BRAIN WITH CONTRAST\nPatient: Kumar, 45M\n"
                "Findings: The brain parenchyma shows normal signal intensity. "
                "No abnormal enhancement seen. Ventricles are normal in size. "
                "No midline shift. No space occupying lesion identified.\n"
                "Impression: Normal MRI Brain. No acute intracranial pathology.\n"
                "Radiologist: Dr. S. Venkat MD Radiology"
            ),
            "filename": "mri_brain.pdf",
        },
        {
            "label": "Ambiguous short text",
            "raw_text": "Patient admitted with fever. Tests done.",
            "filename": "document.pdf",
        },
    ]

    for case in test_cases:
        result = await agent.run(
            raw_text          = case["raw_text"],
            original_filename = case["filename"],
            session_id        = "DEMO",
        )
        print(f"\n{'='*55}")
        print(f"Test     : {case['label']}")
        print(f"Type     : {result['doc_type']}")
        print(f"Confidence: {result['doc_type_confidence']:.0%}")
        print(f"Route    : {result['document_route']}")
        print(f"Multi    : {result['doc_is_multi_type']} | Secondary: {result['secondary_doc_types']}")
        print(f"LLM Used : {result['classification_output']['llm_used']}")
        print(f"Reasoning: {result['classifier_reasoning']}")


if __name__ == "__main__":
    asyncio.run(_demo())
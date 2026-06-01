"""
MediGraph AI — Shared Document Intelligence Pipeline
======================================================
A reusable LangGraph subgraph that processes uploaded documents
(prescriptions, lab reports, bills, insurance documents, discharge
summaries) through a full OCR → classification → extraction →
normalization pipeline.

This is NOT a standalone workflow — it is a shared subgraph invoked
from inside the Medical Workflow and Insurance Workflow whenever
a document is attached to the session.

Pipeline Steps
--------------
  1. document_parser_node      — load file bytes, detect format (PDF/image)
  2. ocr_node                  — extract raw text via Tesseract / PyMuPDF
  3. document_classifier_node  — classify doc type (prescription/report/bill…)
  4. entity_extraction_node    — extract medical/financial entities with Groq
  5. metadata_enrichment_node  — add workflow source, timestamps, patient meta
  6. validation_node           — normalize terminology, clean extracted data
  7. dynamic_router_node       — tag output for calling workflow (medical/insurance)

Invocation
----------
The pipeline is called as a regular LangGraph node from the parent graph:

    from backend.workflows.shared_document_pipeline import document_pipeline_node

    graph.add_node("document_pipeline", document_pipeline_node)
    graph.add_edge("conversation_memory", "document_pipeline")

The node reads state["document_id"] to locate the uploaded file,
processes it end-to-end, and writes all results back into state.

LangGraph integration
---------------------
Reads from state:
    state["document_id"]       : int | None  — DB id of the uploaded document
    state["session_id"]        : str
    state["patient_id"]        : str
    state["workflow_type"]     : str  — medical_general | insurance_claim | …
    state["session_db_id"]     : int

Writes to state:
    state["extracted_text"]    : str   — raw OCR text
    state["extracted_entities"]: dict  — structured entities
    state["doc_type"]          : str   — prescription | lab_report | bill | …
    state["ocr_status"]        : str   — completed | failed | skipped
    state["document_done"]     : bool
    state["doc_summary"]       : str   — one-paragraph summary of the document
    state["normalized_entities"]: dict — normalized + cleaned entity dict

    For medical documents additionally writes:
    state["prescription_medicines"] : list[dict]  — extracted medicines
    state["recommended_tests"]      : list[str]   — tests found in report
    state["diagnosis_from_doc"]     : str         — any diagnosis mentioned

    For insurance documents additionally writes:
    state["claim_type"]        : str
    state["amount"]            : float
    state["hospital_name"]     : str
    state["parsed_dates"]      : dict

Usage (standalone)
------------------
    from backend.workflows.shared_document_pipeline import run_document_pipeline

    result = await run_document_pipeline(
        document_id=42,
        session_id="CH_1091",
        patient_id="PAT_00291",
        workflow_type="medical_general",
    )
    print(result["doc_type"])
    print(result["extracted_entities"])
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

log = logging.getLogger("medigraph.shared_document_pipeline")

# ── Document type constants ───────────────────────────────────────────────────
DOC_PRESCRIPTION      = "prescription"
DOC_LAB_REPORT        = "lab_report"
DOC_DISCHARGE_SUMMARY = "discharge_summary"
DOC_BILL              = "bill"
DOC_INSURANCE_DOC     = "insurance_doc"
DOC_SCAN              = "scan_report"
DOC_UNKNOWN           = "unknown"

VALID_DOC_TYPES = {
    DOC_PRESCRIPTION, DOC_LAB_REPORT, DOC_DISCHARGE_SUMMARY,
    DOC_BILL, DOC_INSURANCE_DOC, DOC_SCAN, DOC_UNKNOWN,
}


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE RUNNER  (orchestrates all sub-steps sequentially)
# ══════════════════════════════════════════════════════════════════════════════

class DocumentPipeline:
    """
    End-to-end document intelligence pipeline.

    Steps are executed sequentially.  Each step is a separate method
    that can be tested in isolation.  Failures in non-critical steps
    are caught and logged — the pipeline never crashes the parent workflow.
    """

    def __init__(self) -> None:
        self._groq = None

    def _get_groq(self):
        if self._groq is None:
            try:
                from groq import Groq  # noqa
                self._groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception as exc:
                log.warning("Could not init Groq client for document pipeline: %s", exc)
        return self._groq

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUNNER
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        document_id:   int,
        session_id:    str,
        patient_id:    str,
        workflow_type: str,
        session_db_id: int = 0,
    ) -> dict[str, Any]:
        """
        Run the full document pipeline for a given document_id.
        Returns a dict of state fields to merge into the LangGraph state.
        """
        result: dict[str, Any] = {
            "extracted_text":     "",
            "extracted_entities": {},
            "normalized_entities": {},
            "doc_type":           DOC_UNKNOWN,
            "ocr_status":         "pending",
            "document_done":      False,
            "doc_summary":        "",
        }

        # ── Step 1: Load document from DB ─────────────────────────────────────
        doc_record = await self._load_document(document_id)
        if not doc_record:
            log.warning("Document %d not found — skipping pipeline", document_id)
            result["ocr_status"] = "skipped"
            result["document_done"] = True
            return result

        stored_path    = doc_record.get("stored_path", "")
        original_name  = doc_record.get("original_filename", "")
        mime_type      = doc_record.get("mime_type", "")

        log.info(
            "Document pipeline START | doc_id=%d | file=%s | session=%s",
            document_id, original_name, session_id,
        )

        # ── Step 2: OCR / text extraction ─────────────────────────────────────
        # FIX: If the background upload pipeline already ran OCR, reuse the
        # cached extracted_text from the DB instead of running OCR again.
        cached_text = doc_record.get("extracted_text", "") or ""
        cached_ocr_status = doc_record.get("ocr_status", "pending")
        if cached_text and cached_ocr_status == "completed":
            log.info(
                "Document pipeline: reusing cached OCR text (%d chars) for doc %d",
                len(cached_text), document_id,
            )
            raw_text = cached_text
        else:
            raw_text = await self._extract_text(stored_path, mime_type)

        result["extracted_text"] = raw_text
        result["ocr_status"] = "completed" if raw_text else "failed"

        if not raw_text:
            log.warning("OCR produced no text for doc %d", document_id)
            result["document_done"] = True
            return result

        # ── Step 3: Document classification ───────────────────────────────────
        doc_type = await self._classify_document(raw_text, original_name, workflow_type)
        result["doc_type"] = doc_type

        # ── Step 4: Entity extraction ─────────────────────────────────────────
        entities = await self._extract_entities(raw_text, doc_type, workflow_type)
        result["extracted_entities"] = entities

        # ── Step 5: Metadata enrichment ───────────────────────────────────────
        entities = self._enrich_metadata(
            entities=entities,
            session_id=session_id,
            patient_id=patient_id,
            workflow_type=workflow_type,
            doc_type=doc_type,
            original_filename=original_name,
        )

        # ── Step 6: Validation & normalization ────────────────────────────────
        normalized = self._normalize_entities(entities, doc_type)
        result["normalized_entities"] = normalized

        # ── Step 7: Build document summary ────────────────────────────────────
        result["doc_summary"] = self._build_doc_summary(raw_text, doc_type, normalized)

        # ── Step 8: Persist OCR results to DB ─────────────────────────────────
        await self._persist_ocr_result(
            document_id=document_id,
            doc_type=doc_type,
            extracted_text=raw_text,
            extracted_entities=entities,
            normalized_entities=normalized,
        )

        # ── Step 9: Update session memory ─────────────────────────────────────
        await self._update_session_memory(
            session_id=session_id,
            document_id=document_id,
            doc_type=doc_type,
            ocr_status="completed",
            extracted_text=raw_text,
            extracted_entities=normalized,
        )

        # ── Step 10: Flatten workflow-specific fields ──────────────────────────
        result.update(self._flatten_for_workflow(normalized, doc_type, workflow_type))
        result["document_done"] = True

        log.info(
            "Document pipeline DONE | doc_id=%d | type=%s | entities=%d",
            document_id,
            doc_type,
            len(normalized),
        )

        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 1 — LOAD DOCUMENT
    # ══════════════════════════════════════════════════════════════════════════

    async def _load_document(self, document_id: int) -> Optional[dict]:
        """Fetch document metadata from SQLite."""
        try:
            from backend.database.db_manager import db  # noqa
            async with db._session_factory() as s:
                from sqlalchemy import select
                from backend.database.models import UploadedDocument
                result = await s.execute(
                    select(UploadedDocument).where(UploadedDocument.id == document_id)
                )
                doc = result.scalar_one_or_none()
                if doc:
                    return {
                        "stored_path":       doc.stored_path,
                        "original_filename": doc.original_filename,
                        "mime_type":         doc.mime_type or "",
                        "doc_type":          doc.doc_type,
                        "ocr_status":        doc.ocr_status,
                        # FIX: return already-extracted text so pipeline can skip re-OCR
                        "extracted_text":    doc.extracted_text or "",
                    }
        except Exception as exc:
            log.error("Failed to load document %d from DB: %s", document_id, exc)
        return None

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 2 — OCR / TEXT EXTRACTION
    # ══════════════════════════════════════════════════════════════════════════

    async def _extract_text(self, file_path: str, mime_type: str) -> str:
        """
        Extract raw text from the file.
        - PDFs       → PyMuPDF (fitz)
        - Images     → Tesseract OCR via pytesseract
        - Text files → direct read
        """
        if not file_path or not os.path.exists(file_path):
            log.warning("File not found at path: %s", file_path)
            return ""

        try:
            # ── PDF ──────────────────────────────────────────────────────────
            if mime_type == "application/pdf" or file_path.lower().endswith(".pdf"):
                return await asyncio.to_thread(self._extract_pdf_text, file_path)

            # ── Images ───────────────────────────────────────────────────────
            elif mime_type.startswith("image/") or file_path.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp")
            ):
                return await asyncio.to_thread(self._extract_image_text, file_path)

            # ── Plain text ───────────────────────────────────────────────────
            else:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()

        except Exception as exc:
            log.error("Text extraction failed for %s: %s", file_path, exc)
            return ""

    @staticmethod
    def _extract_pdf_text(file_path: str) -> str:
        """Extract text from PDF using PyMuPDF."""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            pages_text = []
            for page in doc:
                text = page.get_text("text")
                if text.strip():
                    pages_text.append(text)
                else:
                    # page has no text layer — render as image and OCR
                    try:
                        import pytesseract
                        from PIL import Image
                        import io
                        pix = page.get_pixmap(dpi=200)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_text = pytesseract.image_to_string(img)
                        if ocr_text.strip():
                            pages_text.append(ocr_text)
                    except Exception:
                        pass
            doc.close()
            return "\n".join(pages_text).strip()
        except Exception as exc:
            log.error("PyMuPDF extraction failed: %s", exc)
            return ""

    @staticmethod
    def _extract_image_text(file_path: str) -> str:
        """Extract text from an image using Tesseract OCR."""
        try:
            import pytesseract
            from PIL import Image
            import cv2
            import numpy as np

            # preprocess with OpenCV for better OCR accuracy
            img = cv2.imread(file_path)
            if img is None:
                from PIL import Image as PILImage
                pil_img = PILImage.open(file_path)
                img = np.array(pil_img)

            # grayscale → denoise → threshold
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            denoised = cv2.fastNlMeansDenoising(gray, h=10)
            _, thresh = cv2.threshold(
                denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            pil_image = Image.fromarray(thresh)
            config = "--oem 3 --psm 6"
            text = pytesseract.image_to_string(pil_image, config=config)
            return text.strip()

        except Exception as exc:
            log.error("Tesseract OCR failed: %s", exc)
            # fall back to PIL directly
            try:
                import pytesseract
                from PIL import Image
                img = Image.open(file_path)
                return pytesseract.image_to_string(img).strip()
            except Exception as exc2:
                log.error("PIL OCR fallback also failed: %s", exc2)
                return ""

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 3 — DOCUMENT CLASSIFICATION
    # ══════════════════════════════════════════════════════════════════════════

    async def _classify_document(
        self, text: str, filename: str, workflow_type: str
    ) -> str:
        """
        Classify the document type using keyword heuristics first,
        then LLM if ambiguous.
        """
        text_lower    = text.lower()
        filename_lower = filename.lower()

        # ── Keyword-based classification (fast) ──────────────────────────────
        prescription_kw = [
            "rx", "prescribed by", "doctor name", "tablets", "capsules",
            "dosage", "sig:", "refill", "dispense", "pharmacy",
        ]
        lab_report_kw = [
            "haemoglobin", "hemoglobin", "wbc", "rbc", "platelet", "hba1c",
            "creatinine", "glucose", "cholesterol", "bilirubin", "sgot", "sgpt",
            "blood report", "lab report", "pathology", "reference range",
        ]
        bill_kw = [
            "invoice", "bill", "total amount", "payment due", "receipt",
            "charges", "room charges", "ward charges", "nursing charges",
        ]
        insurance_kw = [
            "policy number", "claim number", "insured", "premium",
            "sum insured", "insurance", "tpa", "cashless",
        ]
        discharge_kw = [
            "discharge summary", "admission date", "discharge date",
            "final diagnosis", "treatment given", "condition at discharge",
        ]
        scan_kw = [
            "ultrasound", "mri", "ct scan", "x-ray", "ecg", "echo",
            "radiologist", "impression:", "findings:", "scan report",
        ]

        scores = {
            DOC_PRESCRIPTION:      sum(1 for kw in prescription_kw if kw in text_lower),
            DOC_LAB_REPORT:        sum(1 for kw in lab_report_kw if kw in text_lower),
            DOC_BILL:              sum(1 for kw in bill_kw if kw in text_lower),
            DOC_INSURANCE_DOC:     sum(1 for kw in insurance_kw if kw in text_lower),
            DOC_DISCHARGE_SUMMARY: sum(1 for kw in discharge_kw if kw in text_lower),
            DOC_SCAN:              sum(1 for kw in scan_kw if kw in text_lower),
        }

        best_type  = max(scores, key=lambda k: scores[k])
        best_score = scores[best_type]

        if best_score >= 2:
            log.info("Document classified as '%s' (score=%d)", best_type, best_score)
            return best_type

        # ── Context hint from workflow type ───────────────────────────────────
        if workflow_type == "insurance_claim" and best_score == 0:
            return DOC_BILL

        # ── Filename hint ─────────────────────────────────────────────────────
        if "prescription" in filename_lower or "rx" in filename_lower:
            return DOC_PRESCRIPTION
        if "report" in filename_lower or "lab" in filename_lower:
            return DOC_LAB_REPORT
        if "bill" in filename_lower or "invoice" in filename_lower:
            return DOC_BILL
        if "discharge" in filename_lower:
            return DOC_DISCHARGE_SUMMARY

        # ── LLM classification for ambiguous docs ─────────────────────────────
        llm_type = await self._llm_classify_document(text[:600])
        return llm_type if llm_type in VALID_DOC_TYPES else DOC_UNKNOWN

    async def _llm_classify_document(self, text_sample: str) -> str:
        """Use Groq to classify ambiguous documents."""
        import json, re
        groq = self._get_groq()
        if not groq:
            return DOC_UNKNOWN

        prompt = (
            "Classify the following medical document into exactly one of these categories:\n"
            "prescription | lab_report | discharge_summary | bill | insurance_doc | scan_report | unknown\n\n"
            f"Document text sample:\n{text_sample}\n\n"
            'Respond ONLY with a JSON object: {"doc_type": "<category>"}'
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model="llama3-8b-8192",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=60,
            )
            return resp.choices[0].message.content.strip()

        try:
            raw = await asyncio.to_thread(_call)
            clean = re.sub(r"```(?:json)?|```", "", raw).strip()
            parsed = json.loads(clean)
            return parsed.get("doc_type", DOC_UNKNOWN)
        except Exception:
            return DOC_UNKNOWN

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 4 — ENTITY EXTRACTION
    # ══════════════════════════════════════════════════════════════════════════

    async def _extract_entities(
        self, text: str, doc_type: str, workflow_type: str
    ) -> dict[str, Any]:
        """
        Extract structured entities from OCR text using Groq.
        The extraction schema differs by document type.
        """
        import json, re
        groq = self._get_groq()
        if not groq:
            return self._keyword_entity_fallback(text, doc_type)

        schema = self._get_extraction_schema(doc_type)
        system_prompt = (
            "You are a medical document entity extraction AI for MediGraph.\n"
            "Extract structured data from the document text.\n"
            "Return ONLY a valid JSON object. No markdown, no explanation.\n\n"
            f"Required JSON schema:\n{json.dumps(schema, indent=2)}"
        )

        user_msg = (
            f"Document type: {doc_type}\n\n"
            f"Document text:\n{text[:5801]}\n\n"
            "Extract all entities according to the schema. "
            "Use null for missing fields, empty lists for missing arrays."
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            return resp.choices[0].message.content.strip()

        try:
            raw = await asyncio.to_thread(_call)
            clean = re.sub(r"```(?:json)?|```", "", raw).strip()
            return json.loads(clean)
        except Exception as exc:
            log.warning("LLM entity extraction failed: %s", exc)
            return self._keyword_entity_fallback(text, doc_type)

    @staticmethod
    def _get_extraction_schema(doc_type: str) -> dict:
        """Return the expected extraction schema for each document type."""
        if doc_type == DOC_PRESCRIPTION:
            return {
                "patient_name":   "string | null",
                "doctor_name":    "string | null",
                "date":           "string | null",
                "medicines": [
                    {
                        "generic_name": "string",
                        "brand_name":   "string | null",
                        "dosage":       "string",
                        "frequency":    "string",
                        "duration":     "string | null",
                        "route":        "string",
                    }
                ],
                "diagnosis":      "string | null",
                "notes":          "string | null",
            }
        elif doc_type == DOC_LAB_REPORT:
            return {
                "patient_name":  "string | null",
                "lab_name":      "string | null",
                "date":          "string | null",
                "test_results": [
                    {
                        "test_name":       "string",
                        "value":           "string",
                        "unit":            "string | null",
                        "reference_range": "string | null",
                        "flag":            "Normal | High | Low | null",
                    }
                ],
                "ordering_doctor": "string | null",
                "clinical_notes":  "string | null",
            }
        elif doc_type == DOC_DISCHARGE_SUMMARY:
            return {
                "patient_name":       "string | null",
                "admission_date":     "string | null",
                "discharge_date":     "string | null",
                "final_diagnosis":    "string | null",
                "treating_doctor":    "string | null",
                "hospital_name":      "string | null",
                "procedures":         ["string"],
                "discharge_medicines": [
                    {"name": "string", "dosage": "string", "frequency": "string"}
                ],
                "follow_up":          "string | null",
            }
        elif doc_type == DOC_BILL:
            return {
                "patient_name":  "string | null",
                "hospital_name": "string | null",
                "bill_date":     "string | null",
                "bill_number":   "string | null",
                "line_items": [
                    {"description": "string", "amount": "number"}
                ],
                "subtotal":      "number | null",
                "tax":           "number | null",
                "total_amount":  "number | null",
                "payment_mode":  "string | null",
            }
        elif doc_type == DOC_INSURANCE_DOC:
            return {
                "policy_number":  "string | null",
                "insured_name":   "string | null",
                "claim_number":   "string | null",
                "insurer":        "string | null",
                "sum_insured":    "number | null",
                "claim_amount":   "number | null",
                "claim_type":     "string | null",
                "admission_date": "string | null",
                "hospital_name":  "string | null",
            }
        elif doc_type == DOC_SCAN:
            return {
                "patient_name":     "string | null",
                "scan_type":        "string | null",
                "date":             "string | null",
                "radiologist":      "string | null",
                "body_part":        "string | null",
                "findings":         "string | null",
                "impression":       "string | null",
                "recommendations":  "string | null",
            }
        else:
            return {
                "document_type": "string",
                "key_entities":  ["string"],
                "summary":       "string | null",
            }

    @staticmethod
    def _keyword_entity_fallback(text: str, doc_type: str) -> dict:
        """Fallback keyword-based entity extraction when LLM is unavailable."""
        import re
        entities: dict[str, Any] = {"raw_text_length": len(text)}

        # extract dates
        date_pattern = re.compile(
            r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2})\b"
        )
        dates = date_pattern.findall(text)
        if dates:
            entities["dates"] = dates[:3]

        # extract amounts
        amount_pattern = re.compile(r"(?:rs\.?|₹|inr)\s*(\d[\d,]*\.?\d*)", re.IGNORECASE)
        amounts = amount_pattern.findall(text)
        if amounts:
            entities["amounts"] = [
                float(a.replace(",", "")) for a in amounts[:5]
            ]

        if doc_type == DOC_PRESCRIPTION:
            # simple medicine keyword extraction
            med_kw = re.findall(
                r"\b([A-Z][a-z]+(?:mycin|cillin|prazole|sartan|statin|pril|olol|mab|nib))\b",
                text,
            )
            entities["medicine_hints"] = list(set(med_kw))[:10]

        return entities

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 5 — METADATA ENRICHMENT
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _enrich_metadata(
        entities: dict,
        session_id: str,
        patient_id: str,
        workflow_type: str,
        doc_type: str,
        original_filename: str,
    ) -> dict:
        """Attach session/workflow metadata to the extracted entities."""
        from datetime import datetime, timezone
        entities["_meta"] = {
            "session_id":       session_id,
            "patient_id":       patient_id,
            "workflow_type":    workflow_type,
            "doc_type":         doc_type,
            "original_filename": original_filename,
            "processed_at":     datetime.now(timezone.utc).isoformat(),
            "pipeline_version": "1.0",
        }
        return entities

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 6 — VALIDATION & NORMALIZATION
    # ══════════════════════════════════════════════════════════════════════════

    def _normalize_entities(self, entities: dict, doc_type: str) -> dict:
        """
        Clean and normalize extracted entities:
        - Standardize drug names (Paracetamol ← Panadol, Crocin, Tylenol)
        - Normalize disease names (Diabetes ← High Sugar, T2DM, DM2)
        - Clean amounts (remove commas, currency symbols)
        - Standardize dates to ISO format
        """
        normalized = dict(entities)

        if doc_type == DOC_PRESCRIPTION:
            normalized = self._normalize_prescription(normalized)
        elif doc_type == DOC_LAB_REPORT:
            normalized = self._normalize_lab_report(normalized)
        elif doc_type == DOC_BILL:
            normalized = self._normalize_bill(normalized)

        return normalized

    @staticmethod
    def _normalize_prescription(entities: dict) -> dict:
        """Normalize medicine names and dosage formats."""
        BRAND_TO_GENERIC = {
            "crocin": "paracetamol", "panadol": "paracetamol",
            "tylenol": "paracetamol", "calpol": "paracetamol",
            "brufen": "ibuprofen",   "advil": "ibuprofen",
            "nurofen": "ibuprofen",  "combiflam": "ibuprofen+paracetamol",
            "augmentin": "amoxicillin+clavulanate",
            "zithromax": "azithromycin", "azax": "azithromycin",
            "pan": "pantoprazole", "pantocid": "pantoprazole",
            "glycomet": "metformin", "glucophage": "metformin",
            "atorva": "atorvastatin", "lipitor": "atorvastatin",
            "ecosprin": "aspirin",
        }
        medicines = entities.get("medicines", [])
        normalized_meds = []
        for med in medicines:
            if isinstance(med, dict):
                name = (med.get("generic_name") or med.get("brand_name") or "").lower()
                generic = BRAND_TO_GENERIC.get(name, name)
                med["generic_name"] = generic.title()
                med["blocked"] = False  # default — drug interaction agent will update
                normalized_meds.append(med)
        entities["medicines"] = normalized_meds
        return entities

    @staticmethod
    def _normalize_lab_report(entities: dict) -> dict:
        """Flag abnormal test results."""
        results = entities.get("test_results", [])
        for result in results:
            if isinstance(result, dict):
                flag = result.get("flag", "")
                if not flag and result.get("value") and result.get("reference_range"):
                    try:
                        val = float(str(result["value"]).replace(",", ""))
                        ref = result["reference_range"]
                        parts = str(ref).split("-")
                        if len(parts) == 2:
                            low, high = float(parts[0].strip()), float(parts[1].strip())
                            if val < low:
                                result["flag"] = "Low"
                            elif val > high:
                                result["flag"] = "High"
                            else:
                                result["flag"] = "Normal"
                    except (ValueError, TypeError):
                        pass
        entities["test_results"] = results
        return entities

    @staticmethod
    def _normalize_bill(entities: dict) -> dict:
        """Clean monetary amounts."""
        for key in ("subtotal", "tax", "total_amount"):
            val = entities.get(key)
            if isinstance(val, str):
                try:
                    entities[key] = float(val.replace(",", "").replace("₹", "").replace("Rs.", "").strip())
                except ValueError:
                    entities[key] = 0.0
        return entities

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 7 — DOCUMENT SUMMARY
    # ══════════════════════════════════════════════════════════════════════════

    def _build_doc_summary(
        self, raw_text: str, doc_type: str, entities: dict
    ) -> str:
        """Build a short human-readable summary of the document."""
        meta = entities.get("_meta", {})

        if doc_type == DOC_PRESCRIPTION:
            meds = entities.get("medicines", [])
            med_names = [m.get("generic_name", "?") for m in meds[:4] if isinstance(m, dict)]
            return (
                f"Prescription document containing {len(meds)} medicine(s): "
                f"{', '.join(med_names) or 'N/A'}. "
                f"Prescribed on {entities.get('date', 'date not found')}."
            )
        elif doc_type == DOC_LAB_REPORT:
            results = entities.get("test_results", [])
            abnormal = [
                r.get("test_name", "?")
                for r in results
                if isinstance(r, dict) and r.get("flag") in ("High", "Low")
            ]
            return (
                f"Lab report with {len(results)} test(s). "
                f"Abnormal values: {', '.join(abnormal) if abnormal else 'None'}."
            )
        elif doc_type == DOC_BILL:
            total = entities.get("total_amount", 0)
            hospital = entities.get("hospital_name", "Unknown hospital")
            return f"Medical bill from {hospital}. Total amount: ₹{total:,.2f}."
        elif doc_type == DOC_DISCHARGE_SUMMARY:
            diagnosis = entities.get("final_diagnosis", "Not specified")
            return (
                f"Discharge summary. Final diagnosis: {diagnosis}. "
                f"Admitted: {entities.get('admission_date', 'N/A')}, "
                f"Discharged: {entities.get('discharge_date', 'N/A')}."
            )
        elif doc_type == DOC_SCAN:
            return (
                f"{entities.get('scan_type', 'Scan')} report. "
                f"Impression: {str(entities.get('impression', 'See report'))[:200]}"
            )
        else:
            word_count = len(raw_text.split())
            return f"Document processed. {word_count} words extracted."

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 8 — PERSIST TO DB
    # ══════════════════════════════════════════════════════════════════════════

    async def _persist_ocr_result(
        self,
        document_id: int,
        doc_type: str,
        extracted_text: str,
        extracted_entities: dict,
        normalized_entities: dict,
    ) -> None:
        """Write OCR results back to the UploadedDocument row in SQLite."""
        try:
            from backend.database.db_manager import db  # noqa
            await db.update_document_ocr(
                doc_db_id          = document_id,
                doc_type           = doc_type,
                ocr_status         = "completed",
                extracted_text     = extracted_text,
                extracted_entities = extracted_entities,
                normalized_entities = normalized_entities,
            )
        except Exception as exc:
            log.warning("Failed to persist OCR result for doc %d: %s", document_id, exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 9 — UPDATE SESSION MEMORY
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_session_memory(
        self,
        session_id: str,
        document_id: int,
        doc_type: str,
        ocr_status: str,
        extracted_text: str,
        extracted_entities: dict,
    ) -> None:
        """Register OCR output in SessionMemory so downstream agents can access it."""
        try:
            from backend.memory.session_memory import session_store  # noqa
            mem = session_store.get(session_id)
            if mem:
                mem.update_document_ocr(
                    doc_db_id          = document_id,
                    ocr_status         = ocr_status,
                    extracted_text     = extracted_text,
                    extracted_entities = extracted_entities,
                )
        except Exception as exc:
            log.warning("Failed to update session memory with OCR result: %s", exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 10 — FLATTEN FOR WORKFLOW
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _flatten_for_workflow(
        normalized: dict, doc_type: str, workflow_type: str
    ) -> dict[str, Any]:
        """
        Pull specific fields from normalized entities into top-level state
        fields that downstream agents expect.
        """
        extra: dict[str, Any] = {}

        if doc_type == DOC_PRESCRIPTION:
            meds = normalized.get("medicines", [])
            extra["prescription_medicines"] = meds
            diag = normalized.get("diagnosis")
            if diag:
                extra["diagnosis_from_doc"] = diag

        elif doc_type == DOC_LAB_REPORT:
            results = normalized.get("test_results", [])
            extra["lab_results"] = results
            # extract any abnormal flags as symptoms hint
            abnormal_tests = [
                r.get("test_name", "") for r in results
                if isinstance(r, dict) and r.get("flag") in ("High", "Low")
            ]
            if abnormal_tests:
                extra["abnormal_lab_findings"] = abnormal_tests

        elif doc_type == DOC_DISCHARGE_SUMMARY:
            diag = normalized.get("final_diagnosis")
            if diag:
                extra["diagnosis_from_doc"] = diag
            meds = normalized.get("discharge_medicines", [])
            if meds:
                extra["prescription_medicines"] = meds

        elif doc_type == DOC_BILL:
            total = normalized.get("total_amount", 0.0)
            hospital = normalized.get("hospital_name", "")
            if total:
                extra["amount"] = total
            if hospital:
                extra["hospital_name"] = hospital

        elif doc_type == DOC_INSURANCE_DOC:
            for key in ("claim_type", "claim_amount", "hospital_name",
                        "policy_number", "claim_number", "sum_insured"):
                if key in normalized:
                    state_key = "amount" if key == "claim_amount" else key
                    extra[state_key] = normalized[key]

        return extra


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_pipeline = DocumentPipeline()


async def document_pipeline_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Shared Document Intelligence Pipeline.

    Reads from state:
        state["document_id"]    : int | None
        state["session_id"]     : str
        state["patient_id"]     : str
        state["workflow_type"]  : str
        state["session_db_id"]  : int

    Writes to state:
        state["extracted_text"]      : str
        state["extracted_entities"]  : dict
        state["normalized_entities"] : dict
        state["doc_type"]            : str
        state["ocr_status"]          : str
        state["document_done"]       : bool
        state["doc_summary"]         : str
        + workflow-specific fields (prescription_medicines, lab_results, etc.)
    """
    document_id = state.get("document_id")

    if not document_id:
        log.info("No document_id in state — skipping document pipeline")
        return {"document_done": True, "ocr_status": "skipped"}

    result = await _pipeline.run(
        document_id   = document_id,
        session_id    = state.get("session_id", ""),
        patient_id    = state.get("patient_id", ""),
        workflow_type = state.get("workflow_type", "medical_general"),
        session_db_id = state.get("session_db_id", 0),
    )

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC CONVENIENCE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

async def run_document_pipeline(
    document_id:   int,
    session_id:    str,
    patient_id:    str,
    workflow_type: str = "medical_general",
    session_db_id: int = 0,
) -> dict[str, Any]:
    """
    Convenience wrapper for running the document pipeline directly
    without going through LangGraph.

    Usage
    -----
        result = await run_document_pipeline(
            document_id=42,
            session_id="CH_1091",
            patient_id="PAT_00291",
            workflow_type="medical_general",
        )
    """
    return await _pipeline.run(
        document_id   = document_id,
        session_id    = session_id,
        patient_id    = patient_id,
        workflow_type = workflow_type,
        session_db_id = session_db_id,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test.
    Creates a temp text file, processes it through the pipeline.

    Run with: python -m backend.workflows.shared_document_pipeline
    """
    import os, tempfile
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")
    os.environ.setdefault("GROQ_API_KEY", "your-groq-api-key")

    # create a fake prescription text file
    prescription_text = """
    Dr. Priya Sharma, MBBS, MD
    MediCare Clinic, Kolkata
    Date: 12/05/2026

    Patient: Aryan Kumar (PAT_00291)
    Diagnosis: Viral Fever

    Rx:
    1. Tab. Paracetamol 500mg - 1 tab TDS x 5 days
    2. Tab. Cetirizine 10mg   - 1 tab OD x 3 days
    3. Tab. Pantoprazole 40mg - 1 tab BD x 5 days

    Advice: Rest, adequate fluids, avoid cold foods.
    Follow-up: 5 days
    """

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(prescription_text)
        tmp_path = f.name

    pipeline = DocumentPipeline()

    # test classification
    doc_type = await pipeline._classify_document(
        prescription_text, "prescription.txt", "medical_general"
    )
    print(f"Classified as: {doc_type}")

    # test entity extraction
    entities = await pipeline._extract_entities(
        prescription_text, doc_type, "medical_general"
    )
    print(f"\nExtracted entities:")
    import json
    print(json.dumps(entities, indent=2, default=str))

    # test normalization
    normalized = pipeline._normalize_entities(entities, doc_type)
    print(f"\nNormalized medicines:")
    for med in normalized.get("medicines", []):
        print(f"  • {med}")

    # test summary
    summary = pipeline._build_doc_summary(prescription_text, doc_type, normalized)
    print(f"\nSummary: {summary}")

    os.unlink(tmp_path)


if __name__ == "__main__":
    asyncio.run(_demo())

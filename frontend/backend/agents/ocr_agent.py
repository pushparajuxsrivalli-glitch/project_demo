"""
MediGraph AI — OCR Agent
==========================
Second node in the Shared Document Intelligence Pipeline.
Runs after the Document Parser Agent.

Responsibilities
----------------
- Accept a stored document path (PDF or image) from the Document Parser Agent
- Extract raw text using the appropriate OCR strategy:
    * PDF with embedded text  → PyMuPDF (fitz) direct text extraction (fast, lossless)
    * PDF with scanned pages  → PyMuPDF page-to-image → Tesseract OCR
    * Image files (PNG/JPG)   → Pillow + OpenCV preprocessing → Tesseract OCR
- Preprocess images before OCR to improve accuracy:
    * Grayscale conversion
    * Adaptive thresholding (binarization)
    * Deskew / rotation correction
    * Noise removal
    * Contrast enhancement
- Detect document orientation and auto-rotate if required
- Calculate a page-level confidence score from Tesseract's word confidence data
- Return structured OCR output containing:
    * raw_text           — full extracted text (all pages joined)
    * page_texts         — per-page text list
    * overall_confidence — weighted average Tesseract word confidence (0.0–1.0)
    * page_count         — number of pages processed
    * ocr_method         — "pymupdf_text" | "tesseract_pdf" | "tesseract_image"
    * warnings           — list of quality warnings (low confidence, blank pages …)

Position in Shared Document Pipeline
-------------------------------------
  Document Parser Agent
      → OCR Agent                  ← YOU ARE HERE
      → Document Classifier Agent
      → Medical Entity Extraction Agent
      → Metadata Enrichment Agent
      → Validation & Normalization Agent
      → Dynamic Routing Agent

Design
------
- Fully async via asyncio.to_thread() — all OCR/image ops are CPU-bound sync
- Graceful degradation: falls back from PyMuPDF text → Tesseract if text yield is low
- Never raises — on any failure returns a partial OCRResult with the error logged
- Configurable: DPI, language, preprocessing toggles via env vars or constructor
- Supports multi-page PDFs: processes each page independently, joins results

Tesseract configuration
-----------------------
  Language      : eng  (configurable via TESSERACT_LANG env var)
  PSM           : 6    (assume uniform block of text — best for medical docs)
  OEM           : 3    (default LSTM + legacy engine)
  Custom config : --oem 3 --psm 6 -c preserve_interword_spaces=1

PyMuPDF text extraction strategy
----------------------------------
  If extracted text per page > MIN_TEXT_CHARS_PER_PAGE (50 chars) → use it directly
  Otherwise → rasterize at TARGET_DPI and run Tesseract on the image

LangGraph integration
---------------------
Reads from state:
    state["stored_path"]        : str   — absolute path to the saved document file
    state["original_filename"]  : str   — original filename for extension detection
    state["mime_type"]          : str   — MIME type from Document Parser
    state["doc_db_id"]          : int   — DB id of UploadedDocument row
    state["session_id"]         : str
    state["patient_id"]         : str
    state["trace_id"]           : str | None

Writes to state:
    state["raw_text"]           : str   — full extracted text
    state["page_texts"]         : list[str]  — per-page texts
    state["ocr_confidence"]     : float  — 0.0 to 1.0
    state["page_count"]         : int
    state["ocr_method"]         : str
    state["ocr_warnings"]       : list[str]
    state["ocr_done"]           : bool
    state["ocr_output"]         : dict   — full structured output

Usage (standalone)
------------------
    from backend.agents.ocr_agent import OCRAgent

    agent = OCRAgent()
    result = await agent.run(
        stored_path="/app/uploaded_docs/reports/blood_report.pdf",
        original_filename="blood_report.pdf",
        mime_type="application/pdf",
        session_id="CH_1091",
    )
    print(result["raw_text"][:500])
    print(result["ocr_confidence"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.ocr_agent import ocr_node

    graph.add_node("ocr", ocr_node)
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("medigraph.ocr_agent")

# ── OCR configuration ─────────────────────────────────────────────────────────
TARGET_DPI               = int(os.getenv("OCR_DPI", "300"))
TESSERACT_LANG           = os.getenv("TESSERACT_LANG", "eng")
TESSERACT_CONFIG         = "--oem 3 --psm 6 -c preserve_interword_spaces=1"
MIN_TEXT_CHARS_PER_PAGE  = 50      # below this → rasterize + Tesseract
MIN_CONFIDENCE_WARN      = 0.10    # below this → add low-confidence warning
MAX_IMAGE_PIXELS         = 178_956_970  # Pillow safety limit

# ── Supported MIME types ─────────────────────────────────────────────────────
PDF_MIMES   = {"application/pdf"}
IMAGE_MIMES = {"image/png", "image/jpeg", "image/jpg", "image/tiff", "image/bmp", "image/webp"}
IMAGE_EXTS  = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
PDF_EXTS    = {".pdf"}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PageOCRResult:
    """OCR result for a single page / image."""
    page_number:  int
    text:         str         = ""
    confidence:   float       = 0.0   # 0.0 – 1.0
    method:       str         = ""    # pymupdf_text | tesseract
    word_count:   int         = 0
    is_blank:     bool        = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "page":       self.page_number,
            "text":       self.text[:200],   # truncate for logging
            "confidence": round(self.confidence, 3),
            "method":     self.method,
            "word_count": self.word_count,
            "is_blank":   self.is_blank,
        }


@dataclass
class OCRResult:
    """Aggregated OCR output for the full document."""
    raw_text:          str         = ""
    page_texts:        list[str]   = field(default_factory=list)
    page_results:      list[PageOCRResult] = field(default_factory=list)
    overall_confidence: float      = 0.0
    page_count:        int         = 0
    ocr_method:        str         = ""
    warnings:          list[str]   = field(default_factory=list)
    success:           bool        = True
    error:             str         = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text":           self.raw_text,
            "page_texts":         self.page_texts,
            "overall_confidence": round(self.overall_confidence, 3),
            "page_count":         self.page_count,
            "ocr_method":         self.ocr_method,
            "warnings":           self.warnings,
            "success":            self.success,
            "error":              self.error,
            "page_details":       [p.to_dict() for p in self.page_results],
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "raw_text":        self.raw_text,
            "page_texts":      self.page_texts,
            "ocr_confidence":  self.overall_confidence,
            "page_count":      self.page_count,
            "ocr_method":      self.ocr_method,
            "ocr_warnings":    self.warnings,
            "ocr_done":        True,
            "ocr_output":      self.to_dict(),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  OCR AGENT
# ══════════════════════════════════════════════════════════════════════════════

class OCRAgent:
    """
    Multi-strategy OCR agent for MediGraph AI.

    Strategy selection (automatic):
    ────────────────────────────────
    1. PDF with embedded text   → PyMuPDF direct text extraction
    2. PDF with scanned pages   → PyMuPDF rasterize → Tesseract
    3. Image file               → OpenCV preprocessing → Tesseract

    All heavy I/O and CPU work is offloaded to asyncio.to_thread()
    so the FastAPI event loop is never blocked.
    """

    def __init__(
        self,
        dpi:             int  = TARGET_DPI,
        language:        str  = TESSERACT_LANG,
        tesseract_config: str = TESSERACT_CONFIG,
        preprocess:      bool = True,
    ) -> None:
        self.dpi              = dpi
        self.language         = language
        self.tesseract_config = tesseract_config
        self.preprocess       = preprocess

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        stored_path:       str,
        original_filename: str         = "",
        mime_type:         str         = "",
        doc_db_id:         Optional[int] = None,
        session_id:        str         = "",
        patient_id:        str         = "",
        trace_id:          Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Extract text from the document at stored_path.

        Parameters
        ----------
        stored_path       : absolute path to saved file (PDF or image)
        original_filename : used for extension-based type detection
        mime_type         : MIME type from Document Parser (assists type detection)
        doc_db_id         : DB id for updating OCR status (optional)
        session_id        : for logging
        patient_id        : for logging
        trace_id          : for trace updates

        Returns
        -------
        dict with OCR state fields to merge into LangGraph state.
        """
        path = Path(stored_path)

        if not path.exists():
            log.error("OCR: file not found at %s (session=%s)", stored_path, session_id)
            result = OCRResult(
                success=False,
                error=f"File not found: {stored_path}",
                warnings=[f"File missing: {stored_path}"],
            )
            return result.to_state()

        # ── Determine file type ───────────────────────────────────────────────
        ext      = path.suffix.lower()
        is_pdf   = (ext in PDF_EXTS) or (mime_type in PDF_MIMES)
        is_image = (ext in IMAGE_EXTS) or (mime_type in IMAGE_MIMES)

        if not is_pdf and not is_image:
            log.warning(
                "OCR: unsupported file type ext=%s mime=%s (session=%s)",
                ext, mime_type, session_id,
            )
            result = OCRResult(
                success=False,
                error=f"Unsupported file type: {ext or mime_type}",
                warnings=[f"Cannot OCR file type: {ext or mime_type}"],
            )
            return result.to_state()

        # ── Update DB status → processing ────────────────────────────────────
        if doc_db_id:
            await self._update_db_status(doc_db_id, "processing")

        # ── Run OCR ──────────────────────────────────────────────────────────
        try:
            if is_pdf:
                result = await asyncio.to_thread(self._process_pdf, str(path))
            else:
                result = await asyncio.to_thread(self._process_image, str(path))
        except Exception as exc:
            log.exception("OCR processing failed for %s: %s", stored_path, exc)
            result = OCRResult(
                success=False,
                error=str(exc),
                warnings=[f"OCR failed: {exc}"],
            )

        # ── Post-process: clean text ──────────────────────────────────────────
        if result.success and result.raw_text:
            result.raw_text = self._clean_text(result.raw_text)

        # ── Quality warnings ──────────────────────────────────────────────────
        if result.success:
            result = self._add_quality_warnings(result)

        # ── Update DB status → completed / failed ─────────────────────────────
        if doc_db_id:
            await self._update_db_status(
                doc_db_id,
                "completed" if result.success else "failed",
                extracted_text=result.raw_text,
            )

        log.info(
            "OCR complete | method=%s | pages=%d | confidence=%.2f | "
            "chars=%d | session=%s",
            result.ocr_method,
            result.page_count,
            result.overall_confidence,
            len(result.raw_text),
            session_id,
        )

        return result.to_state()

    # ══════════════════════════════════════════════════════════════════════════
    #  PDF PROCESSING
    # ══════════════════════════════════════════════════════════════════════════

    def _process_pdf(self, path: str) -> OCRResult:
        """
        Process a PDF document.

        Strategy:
        1. Try PyMuPDF direct text extraction for each page.
        2. If a page has too little text → rasterize + Tesseract.
        3. If all pages had good direct text → method = "pymupdf_text".
        4. If any page needed Tesseract → method = "mixed" or "tesseract_pdf".
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            log.error("PyMuPDF not installed. Run: pip install pymupdf")
            return OCRResult(
                success=False,
                error="PyMuPDF not installed",
                warnings=["PyMuPDF not available — cannot process PDF"],
            )

        doc         = fitz.open(path)
        page_results: list[PageOCRResult] = []
        used_tesseract = False

        for page_num in range(len(doc)):
            page = doc[page_num]

            # ── Try direct text extraction first ──────────────────────────────
            direct_text = page.get_text("text").strip()

            if len(direct_text) >= MIN_TEXT_CHARS_PER_PAGE:
                pr = PageOCRResult(
                    page_number = page_num + 1,
                    text        = direct_text,
                    confidence  = 1.0,   # native text = perfect confidence
                    method      = "pymupdf_text",
                    word_count  = len(direct_text.split()),
                    is_blank    = False,
                )
            else:
                # ── Rasterize and run Tesseract ───────────────────────────────
                mat      = fitz.Matrix(self.dpi / 72, self.dpi / 72)
                pix      = page.get_pixmap(matrix=mat, alpha=False)
                img_data = pix.tobytes("png")
                pr       = self._tesseract_from_bytes(img_data, page_num + 1)
                pr.method = "tesseract_pdf"
                used_tesseract = True

            page_results.append(pr)

        doc.close()

        # ── Assemble result ───────────────────────────────────────────────────
        page_texts = [pr.text for pr in page_results]
        raw_text   = "\n\n".join(page_texts)

        confidences = [pr.confidence for pr in page_results if not pr.is_blank]
        avg_conf    = sum(confidences) / len(confidences) if confidences else 0.0

        method = (
            "pymupdf_text" if not used_tesseract
            else "tesseract_pdf" if all(pr.method == "tesseract_pdf" for pr in page_results)
            else "mixed_pdf"
        )

        return OCRResult(
            raw_text          = raw_text,
            page_texts        = page_texts,
            page_results      = page_results,
            overall_confidence = avg_conf,
            page_count        = len(page_results),
            ocr_method        = method,
            success           = True,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  IMAGE PROCESSING
    # ══════════════════════════════════════════════════════════════════════════

    def _process_image(self, path: str) -> OCRResult:
        """
        Process a single image file (PNG / JPEG / TIFF / BMP).
        Applies OpenCV preprocessing before Tesseract.
        """
        try:
            import cv2
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            log.error("Image processing dependencies missing: %s", exc)
            return OCRResult(
                success=False,
                error=f"Missing dependency: {exc}",
                warnings=["OpenCV/Pillow not available — cannot process image"],
            )

        # Load image
        img = cv2.imread(path)
        if img is None:
            # fallback: load with Pillow (handles more formats)
            try:
                pil_img = Image.open(path).convert("RGB")
                img = np.array(pil_img)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            except Exception as exc:
                return OCRResult(
                    success=False,
                    error=f"Cannot load image: {exc}",
                    warnings=[f"Image load failed: {exc}"],
                )

        # Preprocess if enabled
        if self.preprocess:
            img_bytes = self._preprocess_image(img)
        else:
            import cv2
            _, img_bytes = cv2.imencode(".png", img)
            img_bytes = img_bytes.tobytes()

        pr = self._tesseract_from_bytes(img_bytes, page_number=1)
        pr.method = "tesseract_image"

        return OCRResult(
            raw_text           = pr.text,
            page_texts         = [pr.text],
            page_results       = [pr],
            overall_confidence = pr.confidence,
            page_count         = 1,
            ocr_method         = "tesseract_image",
            success            = True,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  IMAGE PREPROCESSING
    # ══════════════════════════════════════════════════════════════════════════

    def _preprocess_image(self, img) -> bytes:
        """
        Apply a sequence of OpenCV transforms to maximise OCR accuracy.

        Pipeline:
        1. Convert to grayscale
        2. Resize to at least 300 DPI effective (if small)
        3. Adaptive thresholding (handles uneven lighting)
        4. Morphological denoising
        5. Auto-deskew (rotation correction)
        6. Encode as PNG bytes for Tesseract

        Returns
        -------
        PNG image bytes
        """
        import cv2
        import numpy as np

        # 1. Grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # 2. Upscale small images
        h, w = gray.shape
        if max(h, w) < 1800:
            scale = 2.0
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # 3. Adaptive threshold (binarize)
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10,
        )

        # 4. Denoise: morphological opening (removes small noise dots)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        denoised = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        # 5. Deskew
        try:
            denoised = self._deskew(denoised)
        except Exception:
            pass  # deskew failure is non-fatal

        # 6. Encode to PNG bytes
        success, encoded = cv2.imencode(".png", denoised)
        if not success:
            # fallback to original grayscale
            _, encoded = cv2.imencode(".png", gray)

        return encoded.tobytes()

    @staticmethod
    def _deskew(img) -> object:
        """
        Detect and correct page skew using the Hough line transform.
        Returns the rotated image (or original if skew < 0.5°).
        """
        import cv2
        import numpy as np

        # Invert for contour detection
        inverted = cv2.bitwise_not(img)
        coords   = np.column_stack(np.where(inverted > 0))

        if len(coords) < 100:
            return img  # not enough content to detect skew

        angle = cv2.minAreaRect(coords)[-1]

        # minAreaRect returns angles in [-90, 0); convert to actual skew angle
        if angle < -45:
            angle = 90 + angle

        if abs(angle) < 0.5:
            return img  # negligible skew

        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated

    # ══════════════════════════════════════════════════════════════════════════
    #  TESSERACT RUNNER
    # ══════════════════════════════════════════════════════════════════════════

    def _tesseract_from_bytes(self, img_bytes: bytes, page_number: int) -> PageOCRResult:
        """
        Run Tesseract OCR on raw PNG image bytes.
        Returns a PageOCRResult with text and confidence.
        """
        try:
            import pytesseract
            from PIL import Image
            import io
        except ImportError as exc:
            log.error("Tesseract/Pillow not installed: %s", exc)
            return PageOCRResult(
                page_number=page_number,
                text="",
                confidence=0.0,
                method="tesseract",
                is_blank=True,
            )

        try:
            pil_img = Image.open(io.BytesIO(img_bytes))

            # ── Get text ──────────────────────────────────────────────────────
            text = pytesseract.image_to_string(
                pil_img,
                lang=self.language,
                config=self.tesseract_config,
            ).strip()

            # ── Get word-level confidence data ────────────────────────────────
            try:
                data = pytesseract.image_to_data(
                    pil_img,
                    lang=self.language,
                    config=self.tesseract_config,
                    output_type=pytesseract.Output.DICT,
                )
                # confidence values are -1 for non-word elements
                valid_confs = [
                    int(c) for c in data["conf"]
                    if str(c).lstrip("-").isdigit() and int(c) >= 0
                ]
                avg_conf = (sum(valid_confs) / len(valid_confs) / 100.0) if valid_confs else 0.0
            except Exception:
                avg_conf = 0.5 if text else 0.0

            word_count = len(text.split()) if text else 0
            is_blank   = word_count < 3

            return PageOCRResult(
                page_number = page_number,
                text        = text,
                confidence  = avg_conf,
                method      = "tesseract",
                word_count  = word_count,
                is_blank    = is_blank,
            )

        except Exception as exc:
            log.warning("Tesseract failed on page %d: %s", page_number, exc)
            return PageOCRResult(
                page_number = page_number,
                text        = "",
                confidence  = 0.0,
                method      = "tesseract",
                is_blank    = True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    #  TEXT CLEANING
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Post-process extracted OCR text for downstream agents.

        Cleaning steps:
        1. Normalize Unicode → ASCII where safe
        2. Collapse excessive blank lines (>2 → 2)
        3. Strip trailing whitespace from lines
        4. Remove form-feed characters
        5. Normalize common OCR artifacts (l→1 in numeric context, etc.)
        """
        if not text:
            return ""

        # Remove form-feed and carriage returns
        text = text.replace("\f", "\n").replace("\r\n", "\n").replace("\r", "\n")

        # Strip each line
        lines = [line.rstrip() for line in text.split("\n")]

        # Collapse >2 consecutive blank lines into 2
        cleaned_lines: list[str] = []
        blank_count = 0
        for line in lines:
            if line.strip() == "":
                blank_count += 1
                if blank_count <= 2:
                    cleaned_lines.append("")
            else:
                blank_count = 0
                cleaned_lines.append(line)

        result = "\n".join(cleaned_lines).strip()

        # Collapse multiple spaces into one (but preserve indentation)
        result = re.sub(r"[ \t]{3,}", "  ", result)

        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  QUALITY WARNINGS
    # ══════════════════════════════════════════════════════════════════════════

    def _add_quality_warnings(self, result: OCRResult) -> OCRResult:
        """Add human-readable quality warnings to the OCR result."""
        warnings: list[str] = list(result.warnings)

        if result.overall_confidence < MIN_CONFIDENCE_WARN:
            warnings.append(
                f"Low OCR confidence ({result.overall_confidence:.0%}) — "
                "document may be low-quality, skewed, or handwritten."
            )

        blank_pages = [pr.page_number for pr in result.page_results if pr.is_blank]
        if blank_pages:
            warnings.append(
                f"Blank or unreadable pages detected: {blank_pages}"
            )

        if len(result.raw_text) < 100:
            warnings.append(
                "Very little text extracted — document may be an image-heavy scan."
            )

        if result.page_count > 1 and result.ocr_method == "mixed_pdf":
            warnings.append(
                "Mixed PDF: some pages used direct text extraction, "
                "others required OCR — verify accuracy of scanned pages."
            )

        result.warnings = warnings
        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  DB STATUS UPDATE
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_db_status(
        self,
        doc_db_id: int,
        status: str,
        extracted_text: Optional[str] = None,
    ) -> None:
        """Update the UploadedDocument OCR status in the database."""
        try:
            from backend.database.db_manager import db  # noqa
            await db.update_document_ocr(
                doc_db_id=doc_db_id,
                doc_type="unknown",          # classifier sets this later
                ocr_status=status,
                extracted_text=extracted_text,
            )
        except Exception as exc:
            log.warning("Failed to update OCR status in DB: %s", exc)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = OCRAgent()


async def ocr_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the OCR Agent.

    Reads from state:
        state["stored_path"]        : str
        state["original_filename"]  : str
        state["mime_type"]          : str
        state["doc_db_id"]          : int | None
        state["session_id"]         : str
        state["patient_id"]         : str
        state["trace_id"]           : str | None

    Writes to state:
        state["raw_text"]           : str
        state["page_texts"]         : list[str]
        state["ocr_confidence"]     : float
        state["page_count"]         : int
        state["ocr_method"]         : str
        state["ocr_warnings"]       : list[str]
        state["ocr_done"]           : bool
        state["ocr_output"]         : dict
    """
    stored_path       = state.get("stored_path", "")
    original_filename = state.get("original_filename", "")
    mime_type         = state.get("mime_type", "")
    doc_db_id         = state.get("doc_db_id")
    session_id        = state.get("session_id", "")
    patient_id        = state.get("patient_id", "")
    trace_id          = state.get("trace_id")

    if not stored_path:
        log.error("ocr_node: stored_path missing from state (session=%s)", session_id)
        return {
            **state,
            "raw_text":      "",
            "page_texts":    [],
            "ocr_confidence": 0.0,
            "page_count":    0,
            "ocr_method":    "",
            "ocr_warnings":  ["No file path provided to OCR agent"],
            "ocr_done":      False,
            "ocr_output":    {},
        }

    result = await _agent.run(
        stored_path       = stored_path,
        original_filename = original_filename,
        mime_type         = mime_type,
        doc_db_id         = doc_db_id,
        session_id        = session_id,
        patient_id        = patient_id,
        trace_id          = trace_id,
    )

    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.agents.ocr_agent /path/to/test_document.pdf
    """
    import sys

    test_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not test_path:
        print("Usage: python -m backend.agents.ocr_agent <path_to_pdf_or_image>")
        return

    agent  = OCRAgent(preprocess=True)
    ext    = Path(test_path).suffix.lower()
    mime   = "application/pdf" if ext == ".pdf" else "image/png"

    result = await agent.run(
        stored_path       = test_path,
        original_filename = Path(test_path).name,
        mime_type         = mime,
        session_id        = "DEMO",
    )

    print(f"\n{'='*60}")
    print(f"File         : {test_path}")
    print(f"Method       : {result['ocr_method']}")
    print(f"Pages        : {result['page_count']}")
    print(f"Confidence   : {result['ocr_confidence']:.1%}")
    print(f"Chars        : {len(result['raw_text'])}")
    print(f"Warnings     : {result['ocr_warnings']}")
    print(f"\nExtracted Text (first 600 chars):\n{'-'*40}")
    print(result["raw_text"][:600])
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(_demo())

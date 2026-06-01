"""
MediGraph AI — Document Parser Agent
======================================
The FIRST node in the Shared Document Intelligence Pipeline.
Handles all uploaded files before any OCR, classification, or
entity extraction happens.

Position in the shared pipeline
---------------------------------
  Document Upload
      ↓
  Document Parser Agent          ← YOU ARE HERE
      ↓
  OCR Agent
      ↓
  Document Classifier Agent
      ↓
  Medical Entity Extraction Agent
      ↓
  Metadata Enrichment Agent
      ↓
  Validation & Normalization Agent
      ↓
  Dynamic Routing Agent
      ↓
  Return To Calling Workflow

Responsibilities
----------------
- Receive the document_id (DB primary key of an UploadedDocument row)
  from LangGraph state and load the full record from SQLite
- Detect file type from mime_type and extension:
    * PDF   → use PyMuPDF (fitz) to extract raw text page by page
    * Image (PNG / JPG / JPEG / TIFF / BMP / WEBP) → prepare for OCR
    * DOCX  → extract text via python-docx (fallback)
    * TXT   → read directly
- For PDFs: attempt direct text extraction first (digital PDFs);
  fall back to page-image rasterization if extracted text is too short
  (scanned PDF → needs OCR)
- Pre-process image files for OCR:
    * convert to grayscale
    * apply adaptive thresholding
    * denoise (OpenCV)
    * deskew if rotation detected
- Write the raw extracted / pre-processed content into state so the
  OCR Agent can immediately begin its work without re-reading disk
- Persist the OCR status update ("processing") to SQLite
- Detect and flag password-protected or corrupt files early so
  downstream agents don't waste LLM calls on unreadable content
- Log page count, file size, detected format, and extraction method
  to the trace

Design
------
- No LLM calls — this is a pure file I/O + image preprocessing node.
- Uses fitz (PyMuPDF) for PDF operations.
- Uses OpenCV + Pillow for image preprocessing.
- Falls back gracefully at every step; never crashes the pipeline.
- All heavy I/O is wrapped in asyncio.to_thread() to avoid blocking
  the FastAPI event loop.

Supported file types
--------------------
  application/pdf                  → PDF (digital or scanned)
  image/png                        → PNG image
  image/jpeg | image/jpg           → JPEG image
  image/tiff                       → TIFF (common in medical scanners)
  image/bmp                        → BMP
  image/webp                       → WebP
  application/vnd.openxmlformats…  → DOCX
  text/plain                       → Plain text

LangGraph integration
---------------------
Reads from state:
    state["document_id"]    : int    — DB primary key of UploadedDocument
    state["session_id"]     : str
    state["session_db_id"]  : int
    state["workflow_type"]  : str
    state["trace_id"]       : str | None

Writes to state:
    state["doc_db_id"]          : int
    state["doc_path"]           : str    — absolute path on disk
    state["doc_mime_type"]      : str
    state["doc_original_name"]  : str
    state["doc_format"]         : str    — pdf | image | docx | txt | unknown
    state["doc_page_count"]     : int
    state["doc_file_size_bytes"]: int
    state["raw_text"]           : str    — directly extracted text (PDF/DOCX/TXT)
    state["doc_images"]         : list   — list of PIL Image objects (images/scanned PDFs)
    state["needs_ocr"]          : bool   — True if OCR Agent must process this doc
    state["is_scanned_pdf"]     : bool
    state["parse_error"]        : str | None
    state["doc_parse_done"]     : bool

Usage (standalone)
------------------
    from backend.agents.document_parser_agent import DocumentParserAgent

    agent = DocumentParserAgent()
    result = await agent.run(
        document_id=7,
        session_id="CH_1091",
    )
    print(result["doc_format"])
    print(result["needs_ocr"])
    print(result["raw_text"][:300])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.document_parser_agent import document_parser_node

    graph.add_node("document_parser", document_parser_node)
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("medigraph.document_parser_agent")

# ── Minimum text length to consider a PDF "digital" (not scanned) ────────────
MIN_DIGITAL_TEXT_CHARS = 100   # fewer chars per page → likely scanned

# ── DPI for rasterizing scanned PDF pages ────────────────────────────────────
PDF_RASTER_DPI = 200

# ── MIME type → format mapping ────────────────────────────────────────────────
MIME_FORMAT_MAP: dict[str, str] = {
    "application/pdf":                                                    "pdf",
    "image/png":                                                          "image",
    "image/jpeg":                                                         "image",
    "image/jpg":                                                          "image",
    "image/tiff":                                                         "image",
    "image/bmp":                                                          "image",
    "image/webp":                                                         "image",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/msword":                                                 "docx",
    "text/plain":                                                         "txt",
}

# ── Extension → format fallback (when mime_type is absent) ───────────────────
EXT_FORMAT_MAP: dict[str, str] = {
    ".pdf":  "pdf",
    ".png":  "image",
    ".jpg":  "image",
    ".jpeg": "image",
    ".tiff": "image",
    ".tif":  "image",
    ".bmp":  "image",
    ".webp": "image",
    ".docx": "docx",
    ".doc":  "docx",
    ".txt":  "txt",
}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ParseResult:
    """
    Output of the Document Parser Agent.
    Passed downstream to the OCR Agent and Document Classifier Agent.
    """
    doc_db_id:           int              = 0
    doc_path:            str              = ""
    doc_mime_type:       str              = ""
    doc_original_name:   str              = ""
    doc_format:          str              = "unknown"  # pdf | image | docx | txt | unknown
    doc_page_count:      int              = 0
    doc_file_size_bytes: int              = 0
    raw_text:            str              = ""         # directly extracted (non-OCR)
    doc_images:          list             = field(default_factory=list)  # PIL Images
    needs_ocr:           bool             = False
    is_scanned_pdf:      bool             = False
    parse_error:         Optional[str]    = None
    doc_parse_done:      bool             = False

    def to_state(self) -> dict[str, Any]:
        return {
            "doc_db_id":           self.doc_db_id,
            "doc_path":            self.doc_path,
            "doc_mime_type":       self.doc_mime_type,
            "doc_original_name":   self.doc_original_name,
            "doc_format":          self.doc_format,
            "doc_page_count":      self.doc_page_count,
            "doc_file_size_bytes": self.doc_file_size_bytes,
            "raw_text":            self.raw_text,
            "doc_images":          self.doc_images,
            "needs_ocr":           self.needs_ocr,
            "is_scanned_pdf":      self.is_scanned_pdf,
            "parse_error":         self.parse_error,
            "doc_parse_done":      self.doc_parse_done,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT PARSER AGENT
# ══════════════════════════════════════════════════════════════════════════════

class DocumentParserAgent:
    """
    Loads an uploaded document from disk, detects its format, extracts
    raw text where possible, and prepares image data for the OCR Agent.

    No LLM calls.  Pure file I/O + image preprocessing.
    """

    def __init__(self) -> None:
        pass

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        document_id: int,
        session_id: str = "",
        session_db_id: int = 0,
        workflow_type: str = "",
        trace_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Parse the uploaded document identified by document_id.

        Parameters
        ----------
        document_id   : DB primary key of the UploadedDocument row
        session_id    : human-readable session ID (for logging)
        session_db_id : DB integer ID for status updates
        workflow_type : calling workflow (medical_prescription | medical_report | insurance_claim)
        trace_id      : optional trace ID for observability

        Returns
        -------
        dict with parsed document fields to merge into LangGraph state.
        """
        result = ParseResult()

        # ── 1. Load document record from DB ──────────────────────────────────
        doc = await self._load_document_record(document_id)
        if doc is None:
            result.parse_error = f"Document {document_id} not found in database"
            log.error("DocumentParserAgent: %s", result.parse_error)
            return result.to_state()

        result.doc_db_id          = doc["id"]
        result.doc_path           = doc["stored_path"]
        result.doc_mime_type      = doc["mime_type"] or ""
        result.doc_original_name  = doc["original_filename"]
        result.doc_file_size_bytes = doc["file_size_bytes"] or 0

        # ── 2. Mark document as "processing" in DB ────────────────────────────
        await self._set_ocr_status(document_id, "processing")

        # ── 3. Verify file exists on disk ─────────────────────────────────────
        if not os.path.exists(result.doc_path):
            result.parse_error = (
                f"File not found on disk: {result.doc_path}"
            )
            log.error("DocumentParserAgent: %s", result.parse_error)
            await self._set_ocr_status(document_id, "failed")
            return result.to_state()

        # ── 4. Detect format ──────────────────────────────────────────────────
        result.doc_format = self._detect_format(
            mime_type=result.doc_mime_type,
            filename=result.doc_original_name,
        )

        log.info(
            "Parsing document id=%d name=%s format=%s size=%d bytes session=%s",
            document_id,
            result.doc_original_name,
            result.doc_format,
            result.doc_file_size_bytes,
            session_id,
        )

        # ── 5. Parse by format ────────────────────────────────────────────────
        try:
            if result.doc_format == "pdf":
                await self._parse_pdf(result)

            elif result.doc_format == "image":
                await self._parse_image(result)

            elif result.doc_format == "docx":
                await self._parse_docx(result)

            elif result.doc_format == "txt":
                await self._parse_txt(result)

            else:
                # unsupported format — attempt raw text read as last resort
                result.parse_error = (
                    f"Unsupported file format: {result.doc_format} "
                    f"(mime: {result.doc_mime_type})"
                )
                log.warning("DocumentParserAgent: %s", result.parse_error)
                result.needs_ocr = False

        except Exception as exc:
            result.parse_error = f"Parse error: {exc}"
            log.exception(
                "DocumentParserAgent: unexpected error parsing doc %d: %s",
                document_id, exc,
            )
            await self._set_ocr_status(document_id, "failed")
            result.doc_parse_done = True
            return result.to_state()

        # ── 6. Final status ───────────────────────────────────────────────────
        result.doc_parse_done = True

        log.info(
            "Document parsed | id=%d format=%s pages=%d "
            "needs_ocr=%s scanned=%s raw_text_len=%d",
            document_id,
            result.doc_format,
            result.doc_page_count,
            result.needs_ocr,
            result.is_scanned_pdf,
            len(result.raw_text),
        )

        return result.to_state()

    # ══════════════════════════════════════════════════════════════════════════
    #  PDF PARSING
    # ══════════════════════════════════════════════════════════════════════════

    async def _parse_pdf(self, result: ParseResult) -> None:
        """
        Extract text from a PDF using PyMuPDF.

        Strategy
        --------
        1. Open the PDF and count pages.
        2. Extract text from all pages directly (works for digital PDFs).
        3. If total extracted text is too short (< MIN_DIGITAL_TEXT_CHARS per page)
           the PDF is likely scanned → flag needs_ocr=True and rasterize pages.
        4. For rasterized pages, preprocess each image for OCR.
        """
        def _extract() -> tuple[str, int, bool, list]:
            """Synchronous PDF extraction — runs in thread."""
            import fitz  # PyMuPDF  # noqa

            doc = fitz.open(result.doc_path)
            page_count = len(doc)
            pages_text: list[str] = []

            for page in doc:
                pages_text.append(page.get_text("text"))

            full_text = "\n\n".join(pages_text).strip()

            # check if it's a scanned PDF
            avg_chars_per_page = len(full_text) / max(page_count, 1)
            is_scanned = avg_chars_per_page < MIN_DIGITAL_TEXT_CHARS

            page_images: list = []
            if is_scanned:
                # rasterize pages for OCR
                for page in doc:
                    matrix = fitz.Matrix(PDF_RASTER_DPI / 72, PDF_RASTER_DPI / 72)
                    pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY)
                    from PIL import Image  # noqa
                    import io
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    page_images.append(img)

            doc.close()
            return full_text, page_count, is_scanned, page_images

        full_text, page_count, is_scanned, page_images = await asyncio.to_thread(_extract)

        result.doc_page_count = page_count
        result.is_scanned_pdf = is_scanned

        if is_scanned:
            result.needs_ocr = True
            result.raw_text  = ""
            result.doc_images = page_images
            log.info(
                "Scanned PDF detected — %d page images prepared for OCR",
                len(page_images),
            )
        else:
            result.needs_ocr = False
            result.raw_text  = full_text
            log.info(
                "Digital PDF — extracted %d chars from %d pages",
                len(full_text),
                page_count,
            )

    # ══════════════════════════════════════════════════════════════════════════
    #  IMAGE PARSING
    # ══════════════════════════════════════════════════════════════════════════

    async def _parse_image(self, result: ParseResult) -> None:
        """
        Load and preprocess a single image file for OCR.

        Preprocessing pipeline
        ----------------------
        1. Open with Pillow
        2. Convert to RGB then grayscale
        3. Apply adaptive thresholding via OpenCV (binarize)
        4. Denoise with fastNlMeansDenoising
        5. Deskew if skew angle > 0.5°
        """
        def _load_and_preprocess() -> list:
            from PIL import Image  # noqa
            import numpy as np

            img = Image.open(result.doc_path).convert("RGB")
            preprocessed = _preprocess_image(img)
            return [preprocessed]

        images = await asyncio.to_thread(_load_and_preprocess)
        result.doc_page_count = 1
        result.doc_images     = images
        result.needs_ocr      = True
        result.raw_text       = ""

        log.info("Image loaded and preprocessed for OCR: %s", result.doc_original_name)

    # ══════════════════════════════════════════════════════════════════════════
    #  DOCX PARSING
    # ══════════════════════════════════════════════════════════════════════════

    async def _parse_docx(self, result: ParseResult) -> None:
        """
        Extract text from a DOCX file using python-docx.
        DOCX files are always digital — no OCR needed.
        """
        def _extract() -> str:
            try:
                import docx  # noqa
                document = docx.Document(result.doc_path)
                paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
                # also extract text from tables
                for table in document.tables:
                    for row in table.rows:
                        for cell in row.cells:
                            if cell.text.strip():
                                paragraphs.append(cell.text.strip())
                return "\n".join(paragraphs)
            except Exception as exc:
                log.warning("python-docx extraction failed: %s", exc)
                return ""

        text = await asyncio.to_thread(_extract)
        result.raw_text       = text
        result.needs_ocr      = False
        result.doc_page_count = text.count("\f") + 1 if text else 1

        log.info(
            "DOCX parsed — extracted %d chars", len(text)
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  TXT PARSING
    # ══════════════════════════════════════════════════════════════════════════

    async def _parse_txt(self, result: ParseResult) -> None:
        """Read a plain text file directly — no processing needed."""
        def _read() -> str:
            with open(result.doc_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()

        text = await asyncio.to_thread(_read)
        result.raw_text       = text
        result.needs_ocr      = False
        result.doc_page_count = 1

        log.info("TXT file read — %d chars", len(text))

    # ══════════════════════════════════════════════════════════════════════════
    #  FORMAT DETECTION
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _detect_format(mime_type: str, filename: str) -> str:
        """
        Determine the document format from mime_type first,
        then fall back to file extension.
        """
        # normalise mime_type
        mt = (mime_type or "").lower().strip()
        if mt in MIME_FORMAT_MAP:
            return MIME_FORMAT_MAP[mt]

        # fallback to extension
        ext = Path(filename).suffix.lower()
        return EXT_FORMAT_MAP.get(ext, "unknown")

    # ══════════════════════════════════════════════════════════════════════════
    #  DB HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    async def _load_document_record(document_id: int) -> Optional[dict[str, Any]]:
        """Fetch the UploadedDocument row from SQLite."""
        try:
            from backend.database.db_manager import db  # noqa
            from backend.database.models import UploadedDocument
            from sqlalchemy import select

            async with db._session_factory() as s:
                result = await s.execute(
                    select(UploadedDocument).where(UploadedDocument.id == document_id)
                )
                doc = result.scalar_one_or_none()
                if doc is None:
                    return None
                return {
                    "id":                doc.id,
                    "stored_path":       doc.stored_path,
                    "original_filename": doc.original_filename,
                    "mime_type":         doc.mime_type,
                    "file_size_bytes":   doc.file_size_bytes,
                    "ocr_status":        doc.ocr_status,
                }
        except Exception as exc:
            log.error("Failed to load document record %d: %s", document_id, exc)
            return None

    @staticmethod
    async def _set_ocr_status(document_id: int, status: str) -> None:
        """Update the ocr_status field on the UploadedDocument row."""
        try:
            from backend.database.db_manager import db  # noqa
            await db.update_document_ocr(
                doc_db_id=document_id,
                doc_type="unknown",     # classifier will set this later
                ocr_status=status,
            )
        except Exception as exc:
            log.warning(
                "Could not update ocr_status to '%s' for doc %d: %s",
                status, document_id, exc,
            )


# ══════════════════════════════════════════════════════════════════════════════
#  IMAGE PREPROCESSING UTILITY
# ══════════════════════════════════════════════════════════════════════════════

def _preprocess_image(pil_image):
    """
    Preprocess a PIL Image for optimal OCR accuracy.

    Steps
    -----
    1. Convert to grayscale
    2. Adaptive thresholding (binarization)
    3. Denoising
    4. Deskew correction

    Returns a preprocessed PIL Image.
    Falls back to the original grayscale image if OpenCV is unavailable.
    """
    from PIL import Image  # noqa

    # step 1 — grayscale
    gray = pil_image.convert("L")

    try:
        import cv2        # noqa
        import numpy as np

        img_array = np.array(gray)

        # step 2 — adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            img_array,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,    # block size
            10,    # constant subtracted from mean
        )

        # step 3 — denoise
        denoised = cv2.fastNlMeansDenoising(
            thresh,
            h=10,
            templateWindowSize=7,
            searchWindowSize=21,
        )

        # step 4 — deskew
        deskewed = _deskew(denoised)

        return Image.fromarray(deskewed)

    except ImportError:
        log.warning("OpenCV not available — skipping image preprocessing")
        return gray


def _deskew(img_array) -> "np.ndarray":
    """
    Detect and correct skew in a binary image using the Hough transform.
    Returns the corrected image array.
    Only corrects if the detected angle is > 0.5° to avoid unnecessary transforms.
    """
    try:
        import cv2
        import numpy as np

        # find edges
        edges = cv2.Canny(img_array, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=100,
            minLineLength=100,
            maxLineGap=10,
        )

        if lines is None:
            return img_array

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 != 0:
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if abs(angle) < 45:  # ignore near-vertical lines
                    angles.append(angle)

        if not angles:
            return img_array

        median_angle = float(np.median(angles))

        if abs(median_angle) < 0.5:
            return img_array  # skew is negligible

        h, w = img_array.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        corrected = cv2.warpAffine(
            img_array, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        log.debug("Deskewed by %.2f degrees", median_angle)
        return corrected

    except Exception as exc:
        log.warning("Deskew failed: %s", exc)
        return img_array


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = DocumentParserAgent()


async def document_parser_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Document Parser Agent.

    Reads from state:
        state["document_id"]   : int    — UploadedDocument DB primary key
        state["session_id"]    : str
        state["session_db_id"] : int
        state["workflow_type"] : str
        state["trace_id"]      : str | None

    Writes to state:
        state["doc_db_id"]           : int
        state["doc_path"]            : str
        state["doc_mime_type"]       : str
        state["doc_original_name"]   : str
        state["doc_format"]          : str
        state["doc_page_count"]      : int
        state["doc_file_size_bytes"] : int
        state["raw_text"]            : str
        state["doc_images"]          : list
        state["needs_ocr"]           : bool
        state["is_scanned_pdf"]      : bool
        state["parse_error"]         : str | None
        state["doc_parse_done"]      : bool
    """
    document_id = state.get("document_id")

    if not document_id:
        log.error("document_parser_node: no document_id in state — skipping")
        return {
            **state,
            "doc_parse_done": False,
            "parse_error": "No document_id provided in state",
            "needs_ocr": False,
        }

    result = await _agent.run(
        document_id   = document_id,
        session_id    = state.get("session_id", ""),
        session_db_id = state.get("session_db_id", 0),
        workflow_type = state.get("workflow_type", ""),
        trace_id      = state.get("trace_id"),
    )

    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.agents.document_parser_agent

    Requires a real uploaded document in the DB.
    Adjust document_id to a valid row in your local DB.
    """
    import os
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")
    os.environ.setdefault("UPLOADED_DOCS_DIR", "./uploaded_docs")

    from backend.database.db_manager import db  # noqa
    await db.init()

    agent = DocumentParserAgent()

    # ── test with a local file (bypasses DB lookup for demo) ──────────────────
    # To properly test, insert a row into uploaded_documents first.
    test_doc_id = 1   # adjust to a real doc ID in your DB

    result = await agent.run(
        document_id=test_doc_id,
        session_id="CH_TEST",
    )

    print(f"Format     : {result['doc_format']}")
    print(f"Pages      : {result['doc_page_count']}")
    print(f"Needs OCR  : {result['needs_ocr']}")
    print(f"Scanned PDF: {result['is_scanned_pdf']}")
    print(f"Parse Error: {result['parse_error']}")
    print(f"Images     : {len(result['doc_images'])}")
    print(f"Raw text preview:\n{result['raw_text'][:400]}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

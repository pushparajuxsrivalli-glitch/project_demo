"""
MediGraph AI — Upload Routes
=============================
Centralized document upload API.

FIXES applied
-------------
1. upload_document now accepts an optional `session_id` form field so the
   document is linked to the *existing* chat session instead of creating a
   new orphan session every time.
2. mime_type and file_size_bytes are now passed to create_document so the
   OCR pipeline can correctly choose PDF vs image extraction.
3. The document pipeline (OCR + entity extraction) is started as a background
   task immediately after upload, so the results are ready by the time the
   user sends their follow-up message and the workflow runs.
4. session_id and document_id are both returned in the response so the
   frontend can pass document_id when calling POST /api/chat/session/{sid}/message.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from backend.database.db_manager import db
from backend.utils.auth import TokenPayload, get_current_patient
from backend.utils.stream_manager import stream_manager

log = logging.getLogger("medigraph.upload_routes")

router = APIRouter(tags=["Documents"])

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

BASE_UPLOAD_DIR = os.getenv("UPLOADED_DOCS_DIR", "./uploaded_docs")

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}

MAX_FILE_SIZE_MB = 20

DOCUMENT_FOLDERS = {
    "prescription": "prescriptions",
    "report":       "reports",
    "bill":         "bills",
    "insurance":    "insurance",
}

MIME_MAP = {
    ".pdf":  "application/pdf",
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
}

# ensure folders exist on import
for _folder in DOCUMENT_FOLDERS.values():
    os.makedirs(os.path.join(BASE_UPLOAD_DIR, _folder), exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def validate_extension(filename: str) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")


def resolve_upload_folder(document_type: str) -> str:
    return DOCUMENT_FOLDERS.get(document_type, "reports")


async def _resolve_session(
    session_id: str | None,
    patient_id: int,
    workflow_type: str,
):
    """
    Return the ChatSession to attach the document to.
    If session_id is provided and belongs to the patient, use it.
    Otherwise create a lightweight upload session.
    """
    if session_id:
        session_obj = await db.get_session_by_session_id(session_id)
        if session_obj and session_obj.patient_id == patient_id:
            return session_obj
    # fall back — create a new session (upload before chat starts)
    return await db.create_session(
        patient_db_id=patient_id,
        workflow_type=workflow_type,
    )


async def _run_document_pipeline_background(
    document_id: int,
    session_id: str,
    patient_id: str,
    workflow_type: str,
    session_db_id: int,
) -> None:
    """
    Run OCR + entity extraction eagerly in the background right after upload.
    This ensures extracted_text is populated before the workflow reads it.
    """
    try:
        from backend.workflows.shared_document_pipeline import run_document_pipeline
        result = await run_document_pipeline(
            document_id=document_id,
            session_id=session_id,
            patient_id=patient_id,
            workflow_type=workflow_type,
            session_db_id=session_db_id,
        )
        log.info(
            "Background pipeline done | doc_id=%d | type=%s | ocr=%s",
            document_id,
            result.get("doc_type", "unknown"),
            result.get("ocr_status", "unknown"),
        )
    except Exception as exc:
        log.exception("Background pipeline failed | doc_id=%d: %s", document_id, exc)


# ══════════════════════════════════════════════════════════════════════════════
#  SINGLE FILE UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/document", summary="Upload medical/insurance document")
async def upload_document(
    document_type: str = Form(...),
    workflow_type: str = Form(...),
    # FIX 1: accept session_id so we link to the existing chat session
    session_id: str | None = Form(None),
    file: UploadFile = File(...),
    current: TokenPayload = Depends(get_current_patient),
):
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    validate_extension(file.filename)

    # ── save file ─────────────────────────────────────────────────────────────
    ext         = Path(file.filename).suffix.lower()
    unique_name = f"{uuid4().hex}{ext}"
    subfolder   = resolve_upload_folder(document_type)
    save_dir    = os.path.join(BASE_UPLOAD_DIR, subfolder)
    save_path   = os.path.join(save_dir, unique_name)

    content = await file.read()
    if len(content) / 1024 / 1024 > MAX_FILE_SIZE_MB:
        raise HTTPException(status_code=400, detail=f"File exceeds {MAX_FILE_SIZE_MB}MB limit")

    with open(save_path, "wb") as f:
        f.write(content)

    # ── resolve / create session ──────────────────────────────────────────────
    upload_session = await _resolve_session(session_id, patient.id, workflow_type)

    # FIX 2: pass mime_type + file_size so OCR can branch on PDF vs image
    document = await db.create_document(
        session_db_id=upload_session.id,
        original_filename=file.filename,
        stored_path=save_path,
        file_size_bytes=len(content),
        mime_type=MIME_MAP.get(ext, "application/octet-stream"),
    )

    # FIX 3: run OCR pipeline eagerly in background so it's done before workflow
    asyncio.create_task(
        _run_document_pipeline_background(
            document_id=document.id,
            session_id=upload_session.session_id,
            patient_id=patient.patient_id,
            workflow_type=workflow_type,
            session_db_id=upload_session.id,
        )
    )

    await stream_manager.emit_event(
        event_type="document_uploaded",
        source_agent="upload_routes",
        content={
            "file_name":     file.filename,
            "document_type": document_type,
            "document_id":   document.id,
            "session_id":    upload_session.session_id,
        },
        workflow_type=workflow_type,
    )

    log.info(
        "Document uploaded | %s | doc_id=%d | session=%s",
        file.filename, document.id, upload_session.session_id,
    )

    # FIX 4: return both document_id and session_id so the frontend can pass
    # document_id in the subsequent POST /session/{sid}/message body
    return {
        "success":       True,
        "document_id":   document.id,
        "document_type": document_type,
        "file_name":     file.filename,
        "stored_path":   save_path,
        "workflow_type": workflow_type,
        "session_id":    upload_session.session_id,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI FILE UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/documents", summary="Upload multiple documents")
async def upload_multiple_documents(
    document_type: str = Form(...),
    workflow_type: str = Form(...),
    session_id: str | None = Form(None),
    files: list[UploadFile] = File(...),
    current: TokenPayload = Depends(get_current_patient),
):
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    shared_session = await _resolve_session(session_id, patient.id, workflow_type)
    uploaded = []

    for file in files:
        validate_extension(file.filename)
        ext         = Path(file.filename).suffix.lower()
        unique_name = f"{uuid4().hex}{ext}"
        subfolder   = resolve_upload_folder(document_type)
        save_dir    = os.path.join(BASE_UPLOAD_DIR, subfolder)
        save_path   = os.path.join(save_dir, unique_name)

        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)

        document = await db.create_document(
            session_db_id=shared_session.id,
            original_filename=file.filename,
            stored_path=save_path,
            file_size_bytes=len(content),
            mime_type=MIME_MAP.get(ext, "application/octet-stream"),
        )

        asyncio.create_task(
            _run_document_pipeline_background(
                document_id=document.id,
                session_id=shared_session.session_id,
                patient_id=patient.patient_id,
                workflow_type=workflow_type,
                session_db_id=shared_session.id,
            )
        )

        uploaded.append({
            "document_id": document.id,
            "file_name":   file.filename,
            "path":        save_path,
        })

    return {
        "success":        True,
        "uploaded_count": len(uploaded),
        "session_id":     shared_session.session_id,
        "documents":      uploaded,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  GET DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/document/{document_id}", summary="Get document metadata")
async def get_document(
    document_id: int,
    current: TokenPayload = Depends(get_current_patient),
):
    document = await db.get_document_by_id(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "document_id":       document.id,
        "original_filename": document.original_filename,
        "stored_path":       document.stored_path,
        "doc_type":          document.doc_type,
        "ocr_status":        document.ocr_status,
        "uploaded_at":       document.uploaded_at.isoformat() if document.uploaded_at else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  DELETE DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════

@router.delete("/document/{document_id}", summary="Delete uploaded document")
async def delete_document(
    document_id: int,
    current: TokenPayload = Depends(get_current_patient),
):
    document = await db.get_document_by_id(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        if os.path.exists(document.stored_path):
            os.remove(document.stored_path)
    except Exception as exc:
        log.warning("File deletion failed: %s", exc)

    await db.delete_document(document_id)

    return {"success": True, "deleted_document_id": document_id}

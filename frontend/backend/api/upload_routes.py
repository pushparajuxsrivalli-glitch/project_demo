"""
MediGraph AI — Upload Routes
=============================
Centralized document upload API.

Responsibilities
----------------
- Upload prescriptions
- Upload medical reports
- Upload insurance bills
- Upload lab reports
- Upload claim documents
- Store document metadata
- Trigger OCR/document pipeline
- Validate upload types
- Return upload references

Integrated With
----------------
- shared_document_pipeline.py
- OCR agent
- document classifier
- entity extraction
- insurance workflow
- medical workflow
"""

from __future__ import annotations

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

from backend.utils.auth import (
    TokenPayload,
    get_current_patient,
)

from backend.utils.stream_manager import (
    stream_manager,
)

log = logging.getLogger(
    "medigraph.upload_routes"
)

router = APIRouter(
    tags=["Documents"],
)
# NOTE: prefix="/upload" removed — main.py already mounts this at /api/upload
# Having it here too made every route resolve to /api/upload/upload/...

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

BASE_UPLOAD_DIR = os.getenv(
    "UPLOADED_DOCS_DIR",
    "./uploaded_docs",
)

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
}

MAX_FILE_SIZE_MB = 20

DOCUMENT_FOLDERS = {
    "prescription": "prescriptions",
    "report": "reports",
    "bill": "bills",
    "insurance": "insurance",
}

# ensure folders exist
for folder in DOCUMENT_FOLDERS.values():

    os.makedirs(
        os.path.join(BASE_UPLOAD_DIR, folder),
        exist_ok=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def validate_extension(
    filename: str,
):

    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type: {ext}"
            ),
        )


def resolve_upload_folder(
    document_type: str,
):

    return DOCUMENT_FOLDERS.get(
        document_type,
        "reports",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SINGLE FILE UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/document",
    summary="Upload medical/insurance document",
)
async def upload_document(
    document_type: str = Form(...),
    workflow_type: str = Form(...),
    file: UploadFile = File(...),
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    patient = await db.get_patient_by_patient_id(
        current.sub
    )

    if not patient:

        raise HTTPException(
            status_code=404,
            detail="Patient not found",
        )

    validate_extension(
        file.filename
    )

    # ──────────────────────────────────────────────────────────────────────
    #  GENERATE FILE PATH
    # ──────────────────────────────────────────────────────────────────────

    ext = Path(file.filename).suffix

    unique_name = (
        f"{uuid4().hex}{ext}"
    )

    subfolder = resolve_upload_folder(
        document_type
    )

    save_dir = os.path.join(
        BASE_UPLOAD_DIR,
        subfolder,
    )

    save_path = os.path.join(
        save_dir,
        unique_name,
    )

    # ──────────────────────────────────────────────────────────────────────
    #  SAVE FILE
    # ──────────────────────────────────────────────────────────────────────

    content = await file.read()

    file_size_mb = (
        len(content) / 1024 / 1024
    )

    if file_size_mb > MAX_FILE_SIZE_MB:

        raise HTTPException(
            status_code=400,
            detail=(
                f"File exceeds "
                f"{MAX_FILE_SIZE_MB}MB limit"
            ),
        )

    with open(save_path, "wb") as f:

        f.write(content)

    # ──────────────────────────────────────────────────────────────────────
    #  SAVE DOCUMENT RECORD
    # ──────────────────────────────────────────────────────────────────────

    # create_document requires a session_db_id FK — create a lightweight session
    upload_session = await db.create_session(
        patient_db_id=patient.id,
        workflow_type=workflow_type,
    )
    document = await db.create_document(
        session_db_id=upload_session.id,
        original_filename=file.filename,
        stored_path=save_path,
    )

    # ──────────────────────────────────────────────────────────────────────
    #  STREAM EVENT
    # ──────────────────────────────────────────────────────────────────────

    await stream_manager.emit_event(
        event_type="document_uploaded",
        source_agent="upload_routes",
        content={
            "file_name": file.filename,
            "document_type": document_type,
        },
        workflow_type=workflow_type,
    )

    log.info(
        "Document uploaded | %s",
        file.filename,
    )

    return {
        "success": True,
        "document_id": document.id,
        "document_type": document_type,
        "file_name": file.filename,
        "stored_path": save_path,
        "workflow_type": workflow_type,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI FILE UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/documents",
    summary="Upload multiple documents",
)
async def upload_multiple_documents(
    document_type: str = Form(...),
    workflow_type: str = Form(...),
    files: list[UploadFile] = File(...),
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    uploaded = []

    for file in files:

        validate_extension(
            file.filename
        )

        ext = Path(file.filename).suffix

        unique_name = (
            f"{uuid4().hex}{ext}"
        )

        subfolder = resolve_upload_folder(
            document_type
        )

        save_dir = os.path.join(
            BASE_UPLOAD_DIR,
            subfolder,
        )

        save_path = os.path.join(
            save_dir,
            unique_name,
        )

        content = await file.read()

        with open(save_path, "wb") as f:

            f.write(content)

        patient = await db.get_patient_by_patient_id(
            current.sub
        )

        upload_session = await db.create_session(
            patient_db_id=patient.id,
            workflow_type=workflow_type,
        )
        document = await db.create_document(
            session_db_id=upload_session.id,
            original_filename=file.filename,
            stored_path=save_path,
        )

        uploaded.append({
            "document_id": document.id,
            "file_name": file.filename,
            "path": save_path,
        })

    return {
        "success": True,
        "uploaded_count": len(uploaded),
        "documents": uploaded,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  GET DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/document/{document_id}",
    summary="Get document metadata",
)
async def get_document(
    document_id: int,
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    # db.get_document_by_id does not exist in db_manager — query directly
    from sqlalchemy import select
    from backend.database.models import UploadedDocument
    async with db._session_factory() as s:
        result = await s.execute(
            select(UploadedDocument).where(UploadedDocument.id == document_id)
        )
        document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "document_id": document.id,
        "original_filename": document.original_filename,
        "stored_path": document.stored_path,
        "doc_type": document.doc_type,
        "ocr_status": document.ocr_status,
        "uploaded_at": document.uploaded_at.isoformat() if document.uploaded_at else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  DELETE DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════

@router.delete(
    "/document/{document_id}",
    summary="Delete uploaded document",
)
async def delete_document(
    document_id: int,
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    from sqlalchemy import select, delete as sa_delete
    from backend.database.models import UploadedDocument
    async with db._session_factory() as s:
        result = await s.execute(
            select(UploadedDocument).where(UploadedDocument.id == document_id)
        )
        document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        if os.path.exists(document.stored_path):
            os.remove(document.stored_path)
    except Exception as exc:
        log.warning("File deletion failed: %s", exc)

    async with db.session() as s:
        await s.execute(
            sa_delete(UploadedDocument).where(UploadedDocument.id == document_id)
        )

    return {
        "success": True,
        "deleted_document_id": document_id,
    }
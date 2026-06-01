"""
MediGraph AI — Insurance API Routes
====================================
FastAPI routes for the Insurance Claim Workflow.
"""

from __future__ import annotations

import logging
import os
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

from backend.workflows.insurance_workflow import (
    run_insurance_workflow,
)

from backend.tracing.status_updater import (
    status_updater,
)

from backend.utils.stream_manager import (
    stream_manager,
)

log = logging.getLogger("medigraph.insurance_routes")

# FIX: removed prefix="/insurance" — main.py already mounts at /api/insurance
# so keeping it here caused every route to be /api/insurance/insurance/...
router = APIRouter(tags=["Insurance"])

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  START INSURANCE SESSION
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/session/start", summary="Start insurance workflow session")
async def start_insurance_session(
    current: TokenPayload = Depends(get_current_patient),
):
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    trace_id = f"TRC-INS-{uuid4().hex[:12].upper()}"

    # FIX: db.create_session() auto-generates session_id — don't pass a custom one.
    # It accepts: patient_db_id, workflow_type, trace_id, agents_total
    session = await db.create_session(
        patient_db_id=patient.id,
        workflow_type="insurance_claim",
        trace_id=trace_id,
        agents_total=0,
    )

    return {
        "success": True,
        "session_id": session.session_id,   # use the auto-generated id
        "trace_id": trace_id,
        "workflow_type": "insurance_claim",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  INSURANCE CLAIM CHAT
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/chat", summary="Run insurance workflow")
async def insurance_chat(
    session_id: str = Form(...),
    claim_description: str = Form(...),
    claim_type: str = Form("General"),
    amount: float = Form(0.0),
    hospital_name: str = Form(""),
    file: UploadFile | None = File(None),
    current: TokenPayload = Depends(get_current_patient),
):
    session = await db.get_session_by_session_id(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    document_id = None

    if file:
        filename = f"{uuid4().hex}_{file.filename}"
        save_path = os.path.join(UPLOAD_DIR, filename)

        with open(save_path, "wb") as f:
            f.write(await file.read())

        # FIX: db.create_document() signature is:
        #   session_db_id, original_filename, stored_path, file_size_bytes, mime_type
        # The old code passed patient_db_id + wrong kwarg names.
        document = await db.create_document(
            session_db_id=session.id,
            original_filename=file.filename,
            stored_path=save_path,
        )
        document_id = document.id

    await status_updater.workflow_started(
        session_id=session.session_id,
        trace_id=session.trace_id,
        workflow_name="insurance_workflow",
    )

    try:
        result = await run_insurance_workflow(
            session_db_id=session.id,
            patient_db_id=patient.id,
            claim_description=claim_description,
            claim_type=claim_type,
            amount=amount,
            hospital_name=hospital_name,
            document_id=document_id,
            trace_id=session.trace_id,
        )

        await stream_manager.emit_event(
            event_type="insurance_workflow_completed",
            source_agent="insurance_workflow",
            content=result.get("final_response", ""),
            session_id=session.session_id,
            trace_id=session.trace_id,
            workflow_type="insurance_claim",
        )

        await status_updater.workflow_completed(
            session_id=session.session_id,
            trace_id=session.trace_id,
            workflow_name="insurance_workflow",
        )

        return {
            "success": True,
            "trace_id": session.trace_id,
            "workflow_result": result,
        }

    except Exception as exc:
        log.exception("Insurance workflow failed")
        await status_updater.workflow_failed(
            session_id=session.session_id,
            trace_id=session.trace_id,
            workflow_name="insurance_workflow",
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc))


# ══════════════════════════════════════════════════════════════════════════════
#  GET CLAIM STATUS
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/claim/{trace_id}/status", summary="Get claim workflow status")
async def get_claim_status(
    trace_id: str,
    current: TokenPayload = Depends(get_current_patient),
):
    trace = await db.get_trace_by_trace_id(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")

    return {
        "trace_id": trace.trace_id,
        "workflow_stage": trace.workflow_stage,
        "overall_status": trace.overall_status,
        "routing_decision": trace.routing_decision,
        "current_agent": trace.current_agent,
        "updated_at": trace.updated_at.isoformat() if trace.updated_at else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CLAIM HISTORY  (canonical endpoint)
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/claims/history", summary="Get insurance claim history")
async def get_claim_history(
    current: TokenPayload = Depends(get_current_patient),
):
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    # get_sessions_for_patient signature: patient_db_id, workflow_type=None, limit=50
    sessions = await db.get_sessions_for_patient(
        patient_db_id=patient.id,
        workflow_type="insurance_claim",
        limit=100,
    )

    history = [
        {
            "session_id": s.session_id,
            "trace_id": s.trace_id,
            "status": s.status,
            "created_at": s.created_at.isoformat(),
        }
        for s in sessions
    ]

    return {"total_claims": len(history), "claims": history}


# ══════════════════════════════════════════════════════════════════════════════
#  ALIASES  —  /claims  and  /history  both forward to get_claim_history
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/claims", summary="Alias: GET /claims → claim history")
async def get_claims_alias(
    current: TokenPayload = Depends(get_current_patient),
):
    return await get_claim_history(current=current)


@router.get("/history", summary="Alias: GET /history → claim history")
async def get_history_alias(
    current: TokenPayload = Depends(get_current_patient),
):
    return await get_claim_history(current=current)


# ══════════════════════════════════════════════════════════════════════════════
#  SEARCH POLICY CLAUSES
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/policy/search", summary="Search insurance policy clauses")
async def search_policy(
    query: str = Form(...),
    current: TokenPayload = Depends(get_current_patient),
):
    try:
        from backend.rag.insurance_rag import InsuranceRAG
        rag = InsuranceRAG()
        results = await rag.retrieve(query)
        return {"query": query, "results": results, "count": len(results)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

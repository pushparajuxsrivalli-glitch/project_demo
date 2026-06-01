"""
MediGraph AI — Trace Routes
============================
Workflow trace + observability endpoints.

Responsibilities
----------------
- Trace inspection
- Workflow observability
- Human review queue
- Review approvals/rejections
- Trace dashboards
- Session trace history

Used by:
---------
- frontend/pages/trace_dashboard.py
- frontend/pages/session_history.py
- frontend/components/trace_view.py
- frontend/components/workflow_graph.py
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from backend.database.db_manager import db

from backend.utils.auth import (
    TokenPayload,
    get_current_patient,
)

from backend.workflows.human_review_workflow import (
    human_review_workflow,
)

log = logging.getLogger(
    "medigraph.trace_routes"
)

router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  GET TRACE
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/{trace_id}",
    summary="Get complete workflow trace",
)
async def get_trace(
    trace_id: str,
    current: TokenPayload = Depends(
        get_current_patient
    ),
) -> dict[str, Any]:

    trace = await db.get_trace_by_trace_id(
        trace_id
    )

    if not trace:

        raise HTTPException(
            status_code=404,
            detail="Trace not found",
        )

    steps = await db.get_trace_steps(
        trace_id
    )

    return {
        "trace_id": trace.trace_id,
        "workflow_stage": trace.workflow_stage,
        "overall_status": trace.overall_status,
        "routing_decision": trace.routing_decision,
        "current_agent": trace.current_agent,
        "steps": steps,
        "updated_at": (
            trace.updated_at.isoformat()
            if trace.updated_at
            else None
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  GET TRACE STEPS
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/{trace_id}/steps",
    summary="Get workflow trace steps",
)
async def get_trace_steps(
    trace_id: str,
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    steps = await db.get_trace_steps(
        trace_id
    )

    return {
        "trace_id": trace_id,
        "total_steps": len(steps),
        "steps": steps,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE STATUS
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/{trace_id}/status",
    summary="Get workflow status",
)
async def get_trace_status(
    trace_id: str,
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    trace = await db.get_trace_by_trace_id(
        trace_id
    )

    if not trace:

        raise HTTPException(
            status_code=404,
            detail="Trace not found",
        )

    return {
        "trace_id": trace.trace_id,
        "overall_status": trace.overall_status,
        "workflow_stage": trace.workflow_stage,
        "current_agent": trace.current_agent,
        "routing_decision": trace.routing_decision,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION TRACE
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}",
    summary="Get trace by session",
)
async def get_session_trace(
    session_id: str,
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    session = await db.get_session_by_session_id(
        session_id
    )

    if not session:

        raise HTTPException(
            status_code=404,
            detail="Session not found",
        )

    trace = await db.get_trace_by_trace_id(
        session.trace_id
    )

    steps = await db.get_trace_steps(
        session.trace_id
    )

    return {
        "session_id": session_id,
        "trace_id": session.trace_id,
        "workflow_stage": (
            trace.workflow_stage
            if trace
            else None
        ),
        "overall_status": (
            trace.overall_status
            if trace
            else "unknown"
        ),
        "steps": steps,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PATIENT TRACE HISTORY
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/patient/history",
    summary="Get all patient workflow traces",
)
async def get_patient_trace_history(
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

    sessions = await db.get_sessions_for_patient(
        patient_db_id=patient.id,
        limit=100,
    )

    traces = []

    for session in sessions:

        traces.append({
            "session_id": session.session_id,
            "trace_id": session.trace_id,
            "workflow_type": session.workflow_type,
            "status": session.status,
            "created_at": (
                session.created_at.isoformat()
            ),
        })

    return {
        "total_traces": len(traces),
        "traces": traces,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PENDING HUMAN REVIEWS
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/reviews/pending",
    summary="Get pending human reviews",
)
async def get_pending_reviews(
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    reviews = await (
        human_review_workflow
        .get_pending_reviews()
    )

    return {
        "pending_reviews": reviews,
        "total": len(reviews),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  APPROVE REVIEW
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/review/{review_id}/approve",
    summary="Approve human review",
)
async def approve_review(
    review_id: str,
    reviewer_notes: str = "",
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    result = await (
        human_review_workflow
        .approve_review(
            review_id=review_id,
            reviewer_notes=reviewer_notes,
        )
    )

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  REJECT REVIEW
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/review/{review_id}/reject",
    summary="Reject human review",
)
async def reject_review(
    review_id: str,
    reviewer_notes: str = "",
    current: TokenPayload = Depends(
        get_current_patient
    ),
):

    result = await (
        human_review_workflow
        .reject_review(
            review_id=review_id,
            reviewer_notes=reviewer_notes,
        )
    )

    return result
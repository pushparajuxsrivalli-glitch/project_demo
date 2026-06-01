"""
MediGraph AI — Doctor Routes  (Human-in-the-Loop)
==================================================
Endpoints accessible to users with role 'doctor' or 'admin'.

Endpoints
---------
  GET  /api/doctor/approvals          — list pending approvals assigned to this doctor
  GET  /api/doctor/approvals/all      — list ALL pending approvals (admin sees everything)
  POST /api/doctor/approvals/{id}/approve  — approve a pending case
  POST /api/doctor/approvals/{id}/reject   — reject a pending case
  POST /api/doctor/approvals/{id}/escalate — escalate a pending case
  GET  /api/doctor/patients           — list patients assigned to this doctor
  GET  /api/doctor/patients/{patient_id}   — full context for one assigned patient
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.database.db_manager import db
from backend.utils.auth import TokenPayload, get_current_patient, require_doctor

log = logging.getLogger("medigraph.doctor")
router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  REQUEST MODELS
# ══════════════════════════════════════════════════════════════════════════════

class ReviewRequest(BaseModel):
    notes: str | None = None


# ══════════════════════════════════════════════════════════════════════════════
#  LIST PENDING APPROVALS
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/approvals",
    summary="List pending doctor-review cases (enriched with patient context)",
)
async def list_pending_approvals(
    current: TokenPayload = Depends(require_doctor),
) -> list[dict[str, Any]]:
    """
    Returns all pending DoctorApproval records with full session and patient data.
    Doctors see approvals for their assigned patients only.
    Admins see all pending approvals.
    """
    approvals = await db.get_pending_approvals_with_context()

    if current.role == "admin":
        return approvals

    # doctors — filter to their assigned patients
    user = await db.get_user_by_username(current.sub)
    if not user:
        return []
    assigned = await db.get_patients_for_user(user.id)
    assigned_ids = {p.patient_id for p in assigned}

    return [
        a for a in approvals
        if a.get("patient") and a["patient"].get("patient_id") in assigned_ids
    ]


@router.get(
    "/approvals/all",
    summary="List ALL pending approvals regardless of assignment (admin shortcut)",
)
async def list_all_pending_approvals(
    current: TokenPayload = Depends(require_doctor),
) -> list[dict[str, Any]]:
    return await db.get_pending_approvals_with_context()


# ══════════════════════════════════════════════════════════════════════════════
#  APPROVE
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/approvals/{approval_id}/approve",
    summary="Approve a pending case",
)
async def approve_case(
    approval_id: int,
    body: ReviewRequest,
    current: TokenPayload = Depends(require_doctor),
) -> dict[str, str]:
    approval = await _get_approval_or_404(approval_id)
    await db.resolve_doctor_approval(
        session_db_id=approval.session_id,
        decision="approved",
        reviewer_name=current.sub,
        reviewer_notes=body.notes,
    )
    # Update the linked session status so the workflow can resume
    await db.set_session_status(approval.session_id, "completed")
    log.info("Approval %d approved by %s", approval_id, current.sub)
    return {"status": "ok", "decision": "approved"}


# ══════════════════════════════════════════════════════════════════════════════
#  REJECT
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/approvals/{approval_id}/reject",
    summary="Reject a pending case",
)
async def reject_case(
    approval_id: int,
    body: ReviewRequest,
    current: TokenPayload = Depends(require_doctor),
) -> dict[str, str]:
    approval = await _get_approval_or_404(approval_id)
    await db.resolve_doctor_approval(
        session_db_id=approval.session_id,
        decision="rejected",
        reviewer_name=current.sub,
        reviewer_notes=body.notes,
    )
    await db.set_session_status(approval.session_id, "failed")
    log.info("Approval %d rejected by %s", approval_id, current.sub)
    return {"status": "ok", "decision": "rejected"}


# ══════════════════════════════════════════════════════════════════════════════
#  ESCALATE
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/approvals/{approval_id}/escalate",
    summary="Escalate a pending case to senior review",
)
async def escalate_case(
    approval_id: int,
    body: ReviewRequest,
    current: TokenPayload = Depends(require_doctor),
) -> dict[str, str]:
    approval = await _get_approval_or_404(approval_id)
    await db.resolve_doctor_approval(
        session_db_id=approval.session_id,
        decision="escalated",
        reviewer_name=current.sub,
        reviewer_notes=body.notes,
    )
    log.info("Approval %d escalated by %s", approval_id, current.sub)
    return {"status": "ok", "decision": "escalated"}


# ══════════════════════════════════════════════════════════════════════════════
#  PATIENTS ASSIGNED TO THIS DOCTOR
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/patients", summary="List patients assigned to this doctor")
async def list_assigned_patients(
    current: TokenPayload = Depends(require_doctor),
) -> list[dict[str, Any]]:
    user = await db.get_user_by_username(current.sub)
    if not user:
        raise HTTPException(status_code=404, detail="Doctor user not found")
    patients = await db.get_patients_for_user(user.id)
    return [
        {
            "patient_id": p.patient_id,
            "name": p.name,
            "age": p.age,
            "gender": p.gender,
            "blood_group": p.blood_group,
            "email": p.email,
            "phone": p.phone,
            "created_at": p.created_at.isoformat(),
        }
        for p in patients
    ]


@router.get(
    "/patients/{patient_id}",
    summary="Full medical context for an assigned patient",
)
async def get_assigned_patient(
    patient_id: str,
    current: TokenPayload = Depends(require_doctor),
) -> dict[str, Any]:
    """
    Returns the same rich context as /api/auth/me for patients.
    Doctors can only view patients assigned to them (admins bypass this check).
    """
    patient = await db.get_patient_by_patient_id(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    if current.role != "admin":
        user = await db.get_user_by_username(current.sub)
        if user:
            assigned = await db.get_patients_for_user(user.id)
            assigned_ids = {p.patient_id for p in assigned}
            if patient_id not in assigned_ids:
                raise HTTPException(
                    status_code=403,
                    detail="Patient is not assigned to you",
                )

    context = await db.get_patient_full_context(patient.id)
    return context


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _get_approval_or_404(approval_id: int):
    """Fetch a DoctorApproval by its PK or raise 404."""
    from backend.database.models import DoctorApproval
    from sqlalchemy import select
    async with db._session_factory() as s:
        result = await s.execute(
            select(DoctorApproval).where(DoctorApproval.id == approval_id)
        )
        approval = result.scalar_one_or_none()
    if not approval:
        raise HTTPException(status_code=404, detail="Approval record not found")
    if approval.status != "pending":
        raise HTTPException(
            status_code=409,
            detail=f"Approval is already '{approval.status}' — cannot modify",
        )
    return approval

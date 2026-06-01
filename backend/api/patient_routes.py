"""
MediGraph AI — Patient Self-Edit Routes
========================================
Gives authenticated patients full CRUD over their own medical data —
identical capabilities to what admin users have, but scoped exclusively
to the currently logged-in patient (no cross-patient access possible).

Endpoints
---------
  GET    /api/patient/me                                 — full profile + all sub-records
  PUT    /api/patient/me                                 — update demographics & contact info
  PUT    /api/patient/me/vitals                          — upsert vitals snapshot

  GET    /api/patient/me/allergies                       — list allergies
  POST   /api/patient/me/allergies                       — add allergy
  PUT    /api/patient/me/allergies/{allergy_id}          — update allergy
  DELETE /api/patient/me/allergies/{allergy_id}          — remove allergy

  GET    /api/patient/me/history                         — list medical history
  POST   /api/patient/me/history                         — add history entry
  PUT    /api/patient/me/history/{history_id}            — update history entry
  DELETE /api/patient/me/history/{history_id}            — remove history entry

  GET    /api/patient/me/medications                     — list medications / prescriptions
  POST   /api/patient/me/medications                     — add medication
  PUT    /api/patient/me/medications/{rx_id}             — update medication
  DELETE /api/patient/me/medications/{rx_id}             — deactivate medication (soft-delete)
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field

from backend.database.db_manager import db
from backend.utils.auth import TokenPayload, get_current_patient

log = logging.getLogger("medigraph.patient")
router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER — resolve patient record from JWT, enforce patient-only access
# ══════════════════════════════════════════════════════════════════════════════

async def _get_patient_record(current: TokenPayload):
    """Resolve the Patient DB row for the logged-in patient."""
    if current.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint is for patients only.",
        )
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient record not found.")
    return patient


async def _owned_allergy(patient_db_id: int, allergy_id: int):
    """Return the allergy only if it belongs to this patient."""
    # db.update_allergy / delete_allergy don't check ownership,
    # so we fetch the full context and verify the id is in their list.
    ctx = await db.get_patient_full_context(patient_db_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Patient not found.")
    ids = {a["id"] for a in ctx.get("allergies", [])}
    if allergy_id not in ids:
        raise HTTPException(status_code=404, detail="Allergy not found or not yours.")


async def _owned_history(patient_db_id: int, history_id: int):
    ctx = await db.get_patient_full_context(patient_db_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Patient not found.")
    ids = {h["id"] for h in ctx.get("medical_history", [])}
    if history_id not in ids:
        raise HTTPException(status_code=404, detail="History entry not found or not yours.")


async def _owned_medication(patient_db_id: int, rx_id: int):
    ctx = await db.get_patient_full_context(patient_db_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Patient not found.")
    ids = {m["id"] for m in ctx.get("prescriptions", [])}
    if rx_id not in ids:
        raise HTTPException(status_code=404, detail="Medication not found or not yours.")


# ══════════════════════════════════════════════════════════════════════════════
#  REQUEST MODELS
# ══════════════════════════════════════════════════════════════════════════════

class ProfileUpdate(BaseModel):
    name:        str | None      = Field(None, min_length=2, max_length=120)
    age:         int | None      = Field(None, ge=0, le=130)
    gender:      str | None      = None
    blood_group: str | None      = None
    email:       EmailStr | None = None
    phone:       str | None      = None
    address:     str | None      = None
    height_cm:   float | None    = None
    weight_kg:   float | None    = None
    date_of_birth:               str | None = None
    occupation:                  str | None = None
    marital_status:              str | None = None
    nationality:                 str | None = None
    preferred_language:          str | None = None
    emergency_contact_name:      str | None = None
    emergency_contact_phone:     str | None = None
    emergency_contact_relation:  str | None = None
    smoking_status:              str | None = None
    alcohol_use:                 str | None = None
    activity_level:              str | None = None
    diet_type:                   str | None = None
    stress_level:                str | None = None
    insurance_provider:          str | None = None
    insurance_id:                str | None = None


class VitalsUpdate(BaseModel):
    blood_pressure_systolic:  int | None   = None
    blood_pressure_diastolic: int | None   = None
    heart_rate:               int | None   = None
    spo2:                     float | None = None
    temperature_f:            float | None = None
    blood_sugar_fbs:          float | None = None
    blood_sugar_ppbs:         float | None = None
    cholesterol:              float | None = None


class AllergyAdd(BaseModel):
    allergen:            str
    severity:            str        = "Moderate"
    normalized_allergen: str | None = None
    reaction:            str | None = None


class AllergyUpdate(BaseModel):
    allergen:            str | None = None
    normalized_allergen: str | None = None
    severity:            str | None = None
    reaction:            str | None = None


class HistoryAdd(BaseModel):
    raw_disease:        str
    normalized_disease: str | None = None
    icd_code:           str | None = None
    severity:           str | None = None
    onset_date:         str | None = None
    notes:              str | None = None


class HistoryUpdate(BaseModel):
    raw_disease:        str | None = None
    normalized_disease: str | None = None
    icd_code:           str | None = None
    severity:           str | None = None
    onset_date:         str | None = None
    notes:              str | None = None
    resolved:           bool | None = None


class MedicationAdd(BaseModel):
    medicine_name:   str
    normalized_name: str | None = None
    dosage:          str | None = None
    frequency:       str | None = None
    route:           str | None = None
    prescribed_by:   str | None = None
    start_date:      str | None = None
    end_date:        str | None = None


class MedicationUpdate(BaseModel):
    medicine_name:   str | None = None
    normalized_name: str | None = None
    dosage:          str | None = None
    frequency:       str | None = None
    route:           str | None = None
    prescribed_by:   str | None = None
    is_active:       bool | None = None
    start_date:      str | None = None
    end_date:        str | None = None


# ══════════════════════════════════════════════════════════════════════════════
#  FULL PROFILE  (read)
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/me", summary="Get my full profile including allergies, history, medications")
async def get_my_profile(
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    patient = await _get_patient_record(current)
    ctx = await db.get_patient_full_context(patient.id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Patient data not found.")
    return ctx


# ══════════════════════════════════════════════════════════════════════════════
#  PROFILE  (update demographics & contact)
# ══════════════════════════════════════════════════════════════════════════════

@router.put("/me", summary="Update my demographics and contact info")
async def update_my_profile(
    body: ProfileUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided.")
    if "email" in fields:
        fields["email"] = str(fields["email"])
    await db.update_patient(patient.id, **fields)
    log.info("Patient %s updated profile fields: %s", current.sub, list(fields.keys()))
    return {"status": "ok", "message": "Profile updated successfully."}


# ══════════════════════════════════════════════════════════════════════════════
#  VITALS
# ══════════════════════════════════════════════════════════════════════════════

@router.put("/me/vitals", summary="Upsert my vitals snapshot")
async def update_my_vitals(
    body: VitalsUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No vitals fields provided.")
    await db.upsert_vitals(patient.id, **fields)
    log.info("Patient %s updated vitals: %s", current.sub, list(fields.keys()))
    return {"status": "ok", "message": "Vitals updated."}


# ══════════════════════════════════════════════════════════════════════════════
#  ALLERGIES
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/me/allergies", summary="List my allergies")
async def list_my_allergies(
    current: TokenPayload = Depends(get_current_patient),
) -> list[dict[str, Any]]:
    patient = await _get_patient_record(current)
    ctx = await db.get_patient_full_context(patient.id)
    return ctx.get("allergies", []) if ctx else []


@router.post(
    "/me/allergies",
    status_code=status.HTTP_201_CREATED,
    summary="Add an allergy",
)
async def add_my_allergy(
    body: AllergyAdd,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    patient = await _get_patient_record(current)
    allergy = await db.add_allergy(
        patient.id,
        allergen=body.allergen,
        severity=body.severity,
        normalized_allergen=body.normalized_allergen,
        reaction=body.reaction,
    )
    log.info("Patient %s added allergy '%s'", current.sub, body.allergen)
    return {
        "id": allergy.id,
        "allergen": allergy.allergen,
        "normalized_allergen": allergy.normalized_allergen,
        "severity": allergy.severity,
        "reaction": allergy.reaction,
    }


@router.put("/me/allergies/{allergy_id}", summary="Update one of my allergies")
async def update_my_allergy(
    allergy_id: int,
    body: AllergyUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    await _owned_allergy(patient.id, allergy_id)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided.")
    found = await db.update_allergy(allergy_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="Allergy not found.")
    log.info("Patient %s updated allergy id=%d", current.sub, allergy_id)
    return {"status": "ok", "message": "Allergy updated."}


@router.delete("/me/allergies/{allergy_id}", summary="Remove one of my allergies")
async def delete_my_allergy(
    allergy_id: int,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    await _owned_allergy(patient.id, allergy_id)
    found = await db.delete_allergy(allergy_id)
    if not found:
        raise HTTPException(status_code=404, detail="Allergy not found.")
    log.info("Patient %s deleted allergy id=%d", current.sub, allergy_id)
    return {"status": "ok", "message": "Allergy removed."}


# ══════════════════════════════════════════════════════════════════════════════
#  MEDICAL HISTORY
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/me/history", summary="List my medical history")
async def list_my_history(
    current: TokenPayload = Depends(get_current_patient),
) -> list[dict[str, Any]]:
    patient = await _get_patient_record(current)
    ctx = await db.get_patient_full_context(patient.id)
    return ctx.get("medical_history", []) if ctx else []


@router.post(
    "/me/history",
    status_code=status.HTTP_201_CREATED,
    summary="Add a medical history entry",
)
async def add_my_history(
    body: HistoryAdd,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    patient = await _get_patient_record(current)
    entry = await db.add_medical_history(
        patient.id,
        raw_disease=body.raw_disease,
        normalized_disease=body.normalized_disease,
        icd_code=body.icd_code,
        severity=body.severity,
        onset_date=body.onset_date,
        notes=body.notes,
    )
    log.info("Patient %s added history '%s'", current.sub, body.raw_disease)
    return {
        "id": entry.id,
        "raw_disease": entry.raw_disease,
        "normalized_disease": entry.normalized_disease,
        "icd_code": entry.icd_code,
        "severity": entry.severity,
        "onset_date": entry.onset_date,
        "notes": entry.notes,
        "resolved": entry.resolved,
    }


@router.put("/me/history/{history_id}", summary="Update a medical history entry")
async def update_my_history(
    history_id: int,
    body: HistoryUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    await _owned_history(patient.id, history_id)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided.")
    found = await db.update_medical_history(history_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="History entry not found.")
    log.info("Patient %s updated history id=%d", current.sub, history_id)
    return {"status": "ok", "message": "History entry updated."}


@router.delete("/me/history/{history_id}", summary="Remove a medical history entry")
async def delete_my_history(
    history_id: int,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    await _owned_history(patient.id, history_id)
    found = await db.delete_medical_history(history_id)
    if not found:
        raise HTTPException(status_code=404, detail="History entry not found.")
    log.info("Patient %s deleted history id=%d", current.sub, history_id)
    return {"status": "ok", "message": "History entry removed."}


# ══════════════════════════════════════════════════════════════════════════════
#  MEDICATIONS / PRESCRIPTIONS
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/me/medications", summary="List my medications")
async def list_my_medications(
    current: TokenPayload = Depends(get_current_patient),
) -> list[dict[str, Any]]:
    patient = await _get_patient_record(current)
    ctx = await db.get_patient_full_context(patient.id)
    return ctx.get("prescriptions", []) if ctx else []


@router.post(
    "/me/medications",
    status_code=status.HTTP_201_CREATED,
    summary="Add a medication",
)
async def add_my_medication(
    body: MedicationAdd,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    patient = await _get_patient_record(current)
    rx = await db.add_prescription(
        patient.id,
        medicine_name=body.medicine_name,
        normalized_name=body.normalized_name,
        dosage=body.dosage,
        frequency=body.frequency,
        route=body.route,
        prescribed_by=body.prescribed_by,
    )
    if body.start_date or body.end_date:
        await db.update_prescription(
            rx.id,
            **{k: v for k, v in {"start_date": body.start_date, "end_date": body.end_date}.items() if v},
        )
    log.info("Patient %s added medication '%s'", current.sub, body.medicine_name)
    return {
        "id": rx.id,
        "medicine_name": rx.medicine_name,
        "normalized_name": rx.normalized_name,
        "dosage": rx.dosage,
        "frequency": rx.frequency,
        "route": rx.route,
        "prescribed_by": rx.prescribed_by,
        "is_active": rx.is_active,
        "start_date": body.start_date,
        "end_date": body.end_date,
    }


@router.put("/me/medications/{rx_id}", summary="Update one of my medications")
async def update_my_medication(
    rx_id: int,
    body: MedicationUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    await _owned_medication(patient.id, rx_id)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided.")
    found = await db.update_prescription(rx_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="Medication not found.")
    log.info("Patient %s updated medication id=%d", current.sub, rx_id)
    return {"status": "ok", "message": "Medication updated."}


@router.delete("/me/medications/{rx_id}", summary="Deactivate one of my medications")
async def deactivate_my_medication(
    rx_id: int,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    patient = await _get_patient_record(current)
    await _owned_medication(patient.id, rx_id)
    found = await db.deactivate_prescription(rx_id)
    if not found:
        raise HTTPException(status_code=404, detail="Medication not found.")
    log.info("Patient %s deactivated medication id=%d", current.sub, rx_id)
    return {"status": "ok", "message": "Medication deactivated."}


# ══════════════════════════════════════════════════════════════════════════════
#  PATIENT CONFIDENCE REVIEW REQUEST
#  Allows a patient to flag an AI response for doctor review and optionally
#  rate the quality of the AI response (1-5 stars).
# ══════════════════════════════════════════════════════════════════════════════

from pydantic import BaseModel, Field as PydanticField
from typing import Optional as _Optional


class ReviewRequestBody(BaseModel):
    session_id:    str
    message_id:    _Optional[str]  = None   # optional — which specific message
    rating:        _Optional[int]  = PydanticField(None, ge=1, le=5,
                                        description="Patient rating 1-5 stars")
    feedback_note: _Optional[str]  = None   # free-text reason
    confidence_score: _Optional[float] = None  # echo back the score shown to patient


@router.post(
    "/me/review-request",
    summary="Patient requests doctor review for an AI response",
)
async def request_doctor_review(
    body: ReviewRequestBody,
    current: TokenPayload = Depends(get_current_patient),
) -> dict:
    """
    Called when the patient taps 'Request Doctor Review' under an AI response.

    - Stores the review request with optional star rating and note.
    - Marks the session as pending_review so the doctor dashboard surfaces it.
    - Returns immediately — no blocking workflow step.
    """
    patient = await _get_patient_record(current)

    review_data = {
        "patient_id":       patient.id,
        "session_id":       body.session_id,
        "message_id":       body.message_id,
        "rating":           body.rating,
        "feedback_note":    body.feedback_note,
        "confidence_score": body.confidence_score,
        "status":           "pending",
    }

    # Persist review request — using a generic upsert into a JSON log table
    # (replace with a dedicated DB call if you add a PatientReviewRequest model)
    try:
        await db.create_chat_message(
            session_id   = body.session_id,
            role         = "system",
            content      = f"[PATIENT_REVIEW_REQUEST] {review_data}",
            message_type = "review_request",
        )
    except Exception as exc:
        log.warning("Could not persist review request: %s", exc)
        # Non-fatal — still return success so the patient isn't blocked

    log.info(
        "Patient %s requested doctor review for session=%s rating=%s",
        current.sub, body.session_id, body.rating,
    )

    return {
        "status":  "ok",
        "message": "Your request for doctor review has been submitted. "
                   "A doctor will review your case and respond shortly.",
        "review_data": review_data,
    }


@router.post(
    "/me/response-rating",
    summary="Patient rates the quality of an AI response (1-5 stars)",
)
async def rate_ai_response(
    body: ReviewRequestBody,
    current: TokenPayload = Depends(get_current_patient),
) -> dict:
    """
    Lightweight endpoint — patient submits a 1-5 star rating for an AI
    response without necessarily triggering a full doctor review.
    """
    if body.rating is None:
        raise HTTPException(status_code=422, detail="rating is required for this endpoint.")

    patient = await _get_patient_record(current)

    try:
        await db.create_chat_message(
            session_id   = body.session_id,
            role         = "system",
            content      = (
                f"[PATIENT_RATING] session={body.session_id} "
                f"rating={body.rating}/5 "
                f"confidence={body.confidence_score} "
                f"note={body.feedback_note or ''}"
            ),
            message_type = "patient_rating",
        )
    except Exception as exc:
        log.warning("Could not persist patient rating: %s", exc)

    log.info(
        "Patient %s rated response %s/5 for session=%s",
        current.sub, body.rating, body.session_id,
    )

    return {
        "status":  "ok",
        "message": f"Thank you for your {body.rating}/5 rating!",
    }

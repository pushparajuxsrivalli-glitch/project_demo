"""
MediGraph AI — Admin Routes
============================
Endpoints accessible only to users with role 'admin'.

Endpoints
---------
  POST /api/admin/users                               — create a new doctor or admin user
  GET  /api/admin/users                               — list all users (any role)
  GET  /api/admin/users/{id}                          — get a single user
  PUT  /api/admin/users/{id}                          — update user fields (password, active, etc.)
  DELETE /api/admin/users/{id}                        — deactivate a user
  GET  /api/admin/patients                            — list all patients
  GET  /api/admin/patients/{patient_db_id}            — get full patient profile (incl. allergies, history, medications)
  PUT  /api/admin/patients/{patient_db_id}            — update patient demographics + contact info
  POST /api/admin/patients/{patient_db_id}/allergies  — add allergy
  PUT  /api/admin/patients/{patient_db_id}/allergies/{allergy_id}   — update allergy
  DELETE /api/admin/patients/{patient_db_id}/allergies/{allergy_id} — remove allergy
  POST /api/admin/patients/{patient_db_id}/history    — add medical history entry
  PUT  /api/admin/patients/{patient_db_id}/history/{history_id}     — update history entry
  DELETE /api/admin/patients/{patient_db_id}/history/{history_id}   — remove history entry
  POST /api/admin/patients/{patient_db_id}/medications               — add medication
  PUT  /api/admin/patients/{patient_db_id}/medications/{rx_id}       — update medication
  DELETE /api/admin/patients/{patient_db_id}/medications/{rx_id}     — deactivate medication
  POST /api/admin/assign                              — assign a patient to a doctor/admin
  POST /api/admin/assign-all/{user_id}               — assign ALL patients to a user
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field

from backend.database.db_manager import db
from backend.utils.auth import (
    TokenPayload,
    get_current_patient,
    hash_password,
    require_admin,
)

log = logging.getLogger("medigraph.admin")
router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  REQUEST MODELS
# ══════════════════════════════════════════════════════════════════════════════

class CreateUserRequest(BaseModel):
    username:  str             = Field(..., min_length=2, max_length=120)
    password:  str             = Field(..., min_length=6, max_length=72)
    # 'user' is accepted as a UI-friendly alias for 'patient'
    role:      str             = Field(..., pattern="^(doctor|admin|patient|user)$")
    full_name: str | None      = None
    email:     EmailStr | None = None


class UpdateUserRequest(BaseModel):
    password:  str | None      = None
    full_name: str | None      = None
    email:     EmailStr | None = None
    is_active: bool | None     = None


class AssignRequest(BaseModel):
    user_id:    int
    patient_id: int   # patients.id (integer PK)


# ── Patient profile edit models ───────────────────────────────────────────────

class PatientProfileUpdate(BaseModel):
    """Fields admin can update on a patient's core demographics & contact info."""
    name:        str | None      = Field(None, min_length=2, max_length=120)
    age:         int | None      = Field(None, ge=0, le=130)
    gender:      str | None      = None
    blood_group: str | None      = None
    email:       EmailStr | None = None
    phone:       str | None      = None
    address:     str | None      = None
    height_cm:   float | None    = None
    weight_kg:   float | None    = None
    date_of_birth:      str | None = None
    occupation:         str | None = None
    marital_status:     str | None = None
    nationality:        str | None = None
    preferred_language: str | None = None
    # Emergency contact
    emergency_contact_name:     str | None = None
    emergency_contact_phone:    str | None = None
    emergency_contact_relation: str | None = None
    # Lifestyle
    smoking_status: str | None = None
    alcohol_use:    str | None = None
    activity_level: str | None = None
    diet_type:      str | None = None
    stress_level:   str | None = None
    # Insurance
    insurance_provider: str | None = None
    insurance_id:       str | None = None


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
#  CREATE USER
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/users",
    status_code=status.HTTP_201_CREATED,
    summary="Create a new user (doctor / admin / patient)",
)
async def create_user(
    body: CreateUserRequest,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    """
    Admins can create doctor, admin, or patient accounts.
    For patient role, a matching row in the patients table is created and
    linked automatically (patient_fk is set on the user).
    """
    # Normalise: 'user' is a UI-friendly alias for 'patient'
    effective_role = "patient" if body.role == "user" else body.role

    # For doctor/admin, check the requested username isn't already taken upfront
    if effective_role in ("doctor", "admin"):
        existing = await db.get_user_by_username(body.username)
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Username '{body.username}' is already taken",
            )

    # For patient role: create the patients row first so we can link patient_fk
    patient_fk: int | None = None
    effective_username = body.username  # for doctor/admin the form username is used
    if effective_role == "patient":
        patient_record = await db.create_patient(
            name=body.full_name or body.username,
            email=str(body.email) if body.email else None,
        )
        patient_fk = patient_record.id
        # Patient login username must match patient_id (e.g. PAT_00292)
        # so the login flow works identically to self-registered patients
        effective_username = patient_record.patient_id

    user = await db.create_user(
        username=effective_username,
        hashed_password=hash_password(body.password),
        role=effective_role,
        full_name=body.full_name,
        email=str(body.email) if body.email else None,
        patient_fk=patient_fk,
    )

    # If creating a doctor/admin, auto-assign ALL existing patients to them
    if effective_role in ("doctor", "admin"):
        count = await db.assign_all_patients_to_user(user.id)
        log.info("Auto-assigned %d patients to new %s %s", count, effective_role, body.username)

    # If creating a patient, auto-assign to ALL existing doctors and admins
    # (use patient_record.id — the patients table PK, not user.id)
    if effective_role == "patient":
        staff_users = await db.list_users(role="doctor") + await db.list_users(role="admin")
        for staff in staff_users:
            await db.assign_patient_to_user(staff.id, patient_record.id)
        log.info("Auto-assigned new patient %s to %d staff users", body.username, len(staff_users))

    log.info("Admin created user %s [role=%s]", effective_username, effective_role)
    response: dict = {
        "id": user.id,
        "username": user.username,
        "role": user.role,
        "full_name": user.full_name,
        "email": user.email,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat(),
    }
    if effective_role == "patient":
        response["patient_id"] = patient_record.patient_id  # e.g. PAT_00292 — this is their login username
    return response


# ══════════════════════════════════════════════════════════════════════════════
#  LIST USERS
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/users", summary="List all users")
async def list_users(
    role: str | None = None,
    limit: int = 100,
    offset: int = 0,
    _: TokenPayload = Depends(require_admin),
) -> list[dict[str, Any]]:
    users = await db.list_users(role=role, limit=limit, offset=offset)
    return [
        {
            "id": u.id,
            "username": u.username,
            "role": u.role,
            "full_name": u.full_name,
            "email": u.email,
            "is_active": u.is_active,
            "created_at": u.created_at.isoformat(),
        }
        for u in users
    ]


# ══════════════════════════════════════════════════════════════════════════════
#  GET SINGLE USER
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/users/{user_id}", summary="Get a user by ID")
async def get_user(
    user_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    user = await db.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "id": user.id,
        "username": user.username,
        "role": user.role,
        "full_name": user.full_name,
        "email": user.email,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat(),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  UPDATE USER
# ══════════════════════════════════════════════════════════════════════════════

@router.put("/users/{user_id}", summary="Update a user's fields")
async def update_user(
    user_id: int,
    body: UpdateUserRequest,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    user = await db.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    fields: dict[str, Any] = {}
    if body.password is not None:
        fields["hashed_password"] = hash_password(body.password)
    if body.full_name is not None:
        fields["full_name"] = body.full_name
    if body.email is not None:
        fields["email"] = str(body.email)
    if body.is_active is not None:
        fields["is_active"] = body.is_active

    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided")

    await db.update_user(user_id, **fields)
    log.info("Admin updated user_id=%d fields=%s", user_id, list(fields.keys()))
    return {"status": "ok", "message": "User updated"}


# ══════════════════════════════════════════════════════════════════════════════
#  DEACTIVATE USER
# ══════════════════════════════════════════════════════════════════════════════

@router.delete("/users/{user_id}", summary="Deactivate a user account")
async def deactivate_user(
    user_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    user = await db.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    await db.deactivate_user(user_id)
    log.info("Admin deactivated user_id=%d (%s)", user_id, user.username)
    return {"status": "ok", "message": f"User '{user.username}' deactivated"}


# ══════════════════════════════════════════════════════════════════════════════
#  LIST ALL PATIENTS
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/patients", summary="List all patients in the system")
async def list_all_patients(
    limit: int = 100,
    offset: int = 0,
    _: TokenPayload = Depends(require_admin),
) -> list[dict[str, Any]]:
    patients = await db.list_patients(limit=limit, offset=offset)
    return [
        {
            "id": p.id,
            "patient_id": p.patient_id,
            "name": p.name,
            "age": p.age,
            "gender": p.gender,
            "email": p.email,
            "phone": p.phone,
            "created_at": p.created_at.isoformat(),
        }
        for p in patients
    ]


# ══════════════════════════════════════════════════════════════════════════════
#  GET SINGLE PATIENT (full profile)
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/patients/{patient_db_id}", summary="Get full patient profile")
async def get_patient(
    patient_db_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    ctx = await db.get_patient_full_context(patient_db_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="Patient not found")
    return ctx


# ══════════════════════════════════════════════════════════════════════════════
#  UPDATE PATIENT DEMOGRAPHICS / CONTACT INFO
# ══════════════════════════════════════════════════════════════════════════════

@router.put("/patients/{patient_db_id}", summary="Update patient demographics and contact info")
async def update_patient(
    patient_db_id: int,
    body: PatientProfileUpdate,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    patient = await db.get_patient_by_db_id(patient_db_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided")
    if "email" in fields:
        fields["email"] = str(fields["email"])

    await db.update_patient(patient_db_id, **fields)
    log.info("Admin updated patient db_id=%d fields=%s", patient_db_id, list(fields.keys()))
    return {"status": "ok", "message": "Patient profile updated"}


# ══════════════════════════════════════════════════════════════════════════════
#  ALLERGIES
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/patients/{patient_db_id}/allergies", summary="Add an allergy")
async def add_allergy(
    patient_db_id: int,
    body: AllergyAdd,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    patient = await db.get_patient_by_db_id(patient_db_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    allergy = await db.add_allergy(
        patient_db_id,
        allergen=body.allergen,
        severity=body.severity,
        normalized_allergen=body.normalized_allergen,
        reaction=body.reaction,
    )
    log.info("Admin added allergy '%s' to patient db_id=%d", body.allergen, patient_db_id)
    return {
        "id": allergy.id,
        "allergen": allergy.allergen,
        "normalized_allergen": allergy.normalized_allergen,
        "severity": allergy.severity,
        "reaction": allergy.reaction,
    }


@router.put("/patients/{patient_db_id}/allergies/{allergy_id}", summary="Update an allergy")
async def update_allergy(
    patient_db_id: int,
    allergy_id: int,
    body: AllergyUpdate,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided")
    found = await db.update_allergy(allergy_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="Allergy not found")
    log.info("Admin updated allergy id=%d", allergy_id)
    return {"status": "ok", "message": "Allergy updated"}


@router.delete("/patients/{patient_db_id}/allergies/{allergy_id}", summary="Remove an allergy")
async def delete_allergy(
    patient_db_id: int,
    allergy_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    found = await db.delete_allergy(allergy_id)
    if not found:
        raise HTTPException(status_code=404, detail="Allergy not found")
    log.info("Admin deleted allergy id=%d from patient db_id=%d", allergy_id, patient_db_id)
    return {"status": "ok", "message": "Allergy removed"}


# ══════════════════════════════════════════════════════════════════════════════
#  MEDICAL HISTORY
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/patients/{patient_db_id}/history", summary="Add a medical history entry")
async def add_history(
    patient_db_id: int,
    body: HistoryAdd,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    patient = await db.get_patient_by_db_id(patient_db_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    entry = await db.add_medical_history(
        patient_db_id,
        raw_disease=body.raw_disease,
        normalized_disease=body.normalized_disease,
        icd_code=body.icd_code,
        severity=body.severity,
        onset_date=body.onset_date,
        notes=body.notes,
    )
    log.info("Admin added history '%s' to patient db_id=%d", body.raw_disease, patient_db_id)
    return {
        "id": entry.id,
        "raw_disease": entry.raw_disease,
        "normalized_disease": entry.normalized_disease,
        "icd_code": entry.icd_code,
        "severity": entry.severity,
        "onset_date": entry.onset_date,
        "notes": entry.notes,
    }


@router.put("/patients/{patient_db_id}/history/{history_id}", summary="Update a medical history entry")
async def update_history(
    patient_db_id: int,
    history_id: int,
    body: HistoryUpdate,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided")
    found = await db.update_medical_history(history_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="History entry not found")
    log.info("Admin updated history id=%d", history_id)
    return {"status": "ok", "message": "History entry updated"}


@router.delete("/patients/{patient_db_id}/history/{history_id}", summary="Remove a medical history entry")
async def delete_history(
    patient_db_id: int,
    history_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    found = await db.delete_medical_history(history_id)
    if not found:
        raise HTTPException(status_code=404, detail="History entry not found")
    log.info("Admin deleted history id=%d from patient db_id=%d", history_id, patient_db_id)
    return {"status": "ok", "message": "History entry removed"}


# ══════════════════════════════════════════════════════════════════════════════
#  MEDICATIONS (PRESCRIPTIONS)
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/patients/{patient_db_id}/medications", summary="Add a medication")
async def add_medication(
    patient_db_id: int,
    body: MedicationAdd,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    patient = await db.get_patient_by_db_id(patient_db_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    rx = await db.add_prescription(
        patient_db_id,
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
    log.info("Admin added medication '%s' to patient db_id=%d", body.medicine_name, patient_db_id)
    return {
        "id": rx.id,
        "medicine_name": rx.medicine_name,
        "normalized_name": rx.normalized_name,
        "dosage": rx.dosage,
        "frequency": rx.frequency,
        "route": rx.route,
        "prescribed_by": rx.prescribed_by,
        "is_active": rx.is_active,
    }


@router.put("/patients/{patient_db_id}/medications/{rx_id}", summary="Update a medication")
async def update_medication(
    patient_db_id: int,
    rx_id: int,
    body: MedicationUpdate,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided")
    found = await db.update_prescription(rx_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="Medication not found")
    log.info("Admin updated medication id=%d", rx_id)
    return {"status": "ok", "message": "Medication updated"}


@router.delete("/patients/{patient_db_id}/medications/{rx_id}", summary="Deactivate a medication")
async def deactivate_medication(
    patient_db_id: int,
    rx_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    found = await db.deactivate_prescription(rx_id)
    if not found:
        raise HTTPException(status_code=404, detail="Medication not found")
    log.info("Admin deactivated medication id=%d from patient db_id=%d", rx_id, patient_db_id)
    return {"status": "ok", "message": "Medication deactivated"}


# ══════════════════════════════════════════════════════════════════════════════
#  ASSIGN PATIENT TO USER
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/assign", summary="Assign a patient to a doctor or admin user")
async def assign_patient(
    body: AssignRequest,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, str]:
    user = await db.get_user_by_id(body.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.role not in ("doctor", "admin"):
        raise HTTPException(status_code=400, detail="Only doctor/admin users can be assigned patients")

    await db.assign_patient_to_user(body.user_id, body.patient_id)
    log.info("Patient db_id=%d assigned to user_id=%d", body.patient_id, body.user_id)
    return {"status": "ok", "message": "Patient assigned"}


# ══════════════════════════════════════════════════════════════════════════════
#  ASSIGN ALL PATIENTS TO A USER
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/assign-all/{user_id}",
    summary="Assign ALL existing patients to a doctor/admin user",
)
async def assign_all_patients(
    user_id: int,
    _: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    user = await db.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.role not in ("doctor", "admin"):
        raise HTTPException(status_code=400, detail="Only doctor/admin users can be assigned patients")

    count = await db.assign_all_patients_to_user(user_id)
    return {"status": "ok", "assigned_count": count, "user": user.username}

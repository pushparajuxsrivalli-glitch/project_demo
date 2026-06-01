"""
MediGraph AI — Authentication Routes
======================================
Handles patient registration, login, token refresh, and profile endpoints.
Passwords are now persisted in the `users` table (bcrypt) — no more in-memory dict.

Endpoints
---------
  POST   /api/auth/register              — create a new patient account
  POST   /api/auth/login                 — authenticate any user (patient / doctor / admin)
  POST   /api/auth/refresh               — exchange refresh token for new access token
  GET    /api/auth/me                    — get current user profile
  POST   /api/auth/logout                — client-side token discard (stateless)
  PUT    /api/auth/me/vitals             — update patient vitals  (patient only)
  POST   /api/auth/me/allergy            — add an allergy record  (patient only)
  PUT    /api/auth/me/allergy/{id}       — update an allergy record (patient only)
  DELETE /api/auth/me/allergy/{id}       — remove an allergy record (patient only)
  POST   /api/auth/me/history            — add a medical history entry (patient only)
  PUT    /api/auth/me/history/{id}       — update a medical history entry (patient only)
  DELETE /api/auth/me/history/{id}       — remove a medical history entry (patient only)
  PUT    /api/auth/me/profile            — edit personal / demographic details (patient only)
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field

from backend.database.db_manager import db
from backend.utils.auth import (
    TokenPair,
    TokenPayload,
    create_token_pair,
    get_current_patient,
    hash_password,
    verify_password,
)

log = logging.getLogger("medigraph.auth")
router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  REQUEST / RESPONSE MODELS
# ══════════════════════════════════════════════════════════════════════════════

class RegisterRequest(BaseModel):
    # Core
    name:        str             = Field(..., min_length=2, max_length=120)
    password:    str             = Field(..., min_length=6, max_length=72)
    age:         int | None      = Field(None, ge=0, le=130)
    gender:      str | None      = None
    blood_group: str | None      = None
    email:       EmailStr | None = None
    phone:       str | None      = None
    address:     str | None      = None
    height_cm:   float | None    = None
    weight_kg:   float | None    = None

    # Extended demographics
    date_of_birth:      str | None = None   # e.g. "1990-04-15"
    occupation:         str | None = None
    marital_status:     str | None = None   # Single | Married | Divorced | Widowed
    nationality:        str | None = None
    preferred_language: str | None = None

    # Emergency contact
    emergency_contact_name:     str | None = None
    emergency_contact_phone:    str | None = None
    emergency_contact_relation: str | None = None

    # Lifestyle
    smoking_status: str | None = None   # Never | Former | Current
    alcohol_use:    str | None = None   # None | Occasional | Moderate | Heavy
    activity_level: str | None = None   # Sedentary | Light | Moderate | Active
    diet_type:      str | None = None   # Vegetarian | Vegan | Non-vegetarian …
    stress_level:   str | None = None   # Low | Moderate | High

    # Insurance / identity
    insurance_provider: str | None = None
    insurance_id:       str | None = None
    aadhar_last4:       str | None = Field(None, min_length=4, max_length=4)


class LoginRequest(BaseModel):
    username: str = Field(..., description="patient_id (PAT_xxxxx), doctor username, or admin username")
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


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
    severity:            str | None = None
    normalized_allergen: str | None = None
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


class ProfileUpdate(BaseModel):
    """Fields a patient is allowed to edit on their own profile."""
    name:        str | None      = Field(None, min_length=2, max_length=120)
    age:         int | None      = Field(None, ge=0, le=130)
    gender:      str | None      = None
    blood_group: str | None      = None
    email:       EmailStr | None = None
    phone:       str | None      = None
    address:     str | None      = None
    height_cm:   float | None    = None
    weight_kg:   float | None    = None

    # Extended demographics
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

    # Insurance / identity
    insurance_provider: str | None = None
    insurance_id:       str | None = None


# ══════════════════════════════════════════════════════════════════════════════
#  REGISTER  (patients only — doctors/admins are created by admin endpoints)
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/register",
    response_model=TokenPair,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new patient account",
)
async def register(body: RegisterRequest) -> TokenPair:
    """
    Create a new Patient record + a User auth row, then return a token pair.
    The patient_id (e.g. PAT_00292) becomes the username for login.
    """
    # 1. Create the patient demographics row
    patient = await db.create_patient(
        name=body.name,
        age=body.age,
        gender=body.gender,
        blood_group=body.blood_group,
        email=str(body.email) if body.email else None,
        phone=body.phone,
        address=body.address,
        height_cm=body.height_cm,
        weight_kg=body.weight_kg,
        date_of_birth=body.date_of_birth,
        occupation=body.occupation,
        marital_status=body.marital_status,
        nationality=body.nationality,
        preferred_language=body.preferred_language,
        emergency_contact_name=body.emergency_contact_name,
        emergency_contact_phone=body.emergency_contact_phone,
        emergency_contact_relation=body.emergency_contact_relation,
        smoking_status=body.smoking_status,
        alcohol_use=body.alcohol_use,
        activity_level=body.activity_level,
        diet_type=body.diet_type,
        stress_level=body.stress_level,
        insurance_provider=body.insurance_provider,
        insurance_id=body.insurance_id,
        aadhar_last4=body.aadhar_last4,
    )

    # 2. Create the persistent auth row
    await db.create_user(
        username=patient.patient_id,
        hashed_password=hash_password(body.password),
        role="patient",
        full_name=body.name,
        email=str(body.email) if body.email else None,
        patient_fk=patient.id,
    )

    # 3. Map this new patient to ALL existing doctor and admin users
    staff_users = await db.list_users(role="doctor") + await db.list_users(role="admin")
    for staff in staff_users:
        await db.assign_patient_to_user(staff.id, patient.id)

    log.info("Registered new patient %s", patient.patient_id)
    return create_token_pair(patient.patient_id, role="patient")


# ══════════════════════════════════════════════════════════════════════════════
#  LOGIN  (works for patient / doctor / admin)
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/login",
    response_model=TokenPair,
    summary="Authenticate with username + password",
)
async def login(body: LoginRequest) -> TokenPair:
    """
    Patients log in with their patient_id (PAT_xxxxx).
    Doctors and admins log in with their chosen username.
    Returns an access + refresh token pair.
    """
    user = await db.get_user_by_username(body.username)
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    if not verify_password(body.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    log.info("User %s [%s] logged in", user.username, user.role)
    return create_token_pair(user.username, role=user.role)


# ══════════════════════════════════════════════════════════════════════════════
#  REFRESH
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/refresh", summary="Exchange a refresh token for a new access token")
async def refresh_token(body: RefreshRequest) -> dict[str, str]:
    from backend.utils.auth import refresh_access_token
    new_access = refresh_access_token(body.refresh_token)
    return {"access_token": new_access, "token_type": "bearer"}


# ══════════════════════════════════════════════════════════════════════════════
#  CURRENT USER PROFILE
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/me", summary="Get the full profile of the currently logged-in user")
async def get_me(
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    """
    For patients: returns full patient context (demographics, vitals, history…).
    Falls back to the patients table directly when no User row exists (e.g.
    patients imported directly into the DB without going through /register).

    For doctors/admins: returns user info + list of assigned patients.
    """
    if current.role == "patient":
        # Look up the patient record directly — does NOT require a User row.
        patient = await db.get_patient_by_patient_id(current.sub)
        if not patient:
            raise HTTPException(status_code=404, detail="Patient record not found")
        context = await db.get_patient_full_context(patient.id)
        return {"role": "patient", **context}

    # doctor / admin — always need the User row
    user = await db.get_user_by_username(current.sub)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    assigned = await db.get_patients_for_user(user.id)
    return {
        "role": current.role,
        "username": user.username,
        "full_name": user.full_name,
        "email": user.email,
        "assigned_patients": [
            {
                "patient_id": p.patient_id,
                "name": p.name,
                "age": p.age,
                "gender": p.gender,
            }
            for p in assigned
        ],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  UPDATE VITALS  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.put("/me/vitals", summary="Upsert the current patient's vitals snapshot")
async def update_vitals(
    body: VitalsUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can update vitals here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No vitals fields provided")
    await db.upsert_vitals(patient.id, **fields)
    log.info("Vitals updated for %s", current.sub)
    return {"status": "ok", "message": "Vitals updated successfully"}


# ══════════════════════════════════════════════════════════════════════════════
#  ADD ALLERGY  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/me/allergy",
    status_code=status.HTTP_201_CREATED,
    summary="Add an allergy record for the current patient",
)
async def add_allergy(
    body: AllergyAdd,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can add allergies here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    allergy = await db.add_allergy(
        patient_db_id=patient.id,
        allergen=body.allergen,
        severity=body.severity,
        normalized_allergen=body.normalized_allergen,
        reaction=body.reaction,
    )
    log.info("Allergy '%s' added for %s", body.allergen, current.sub)
    return {
        "id": allergy.id,
        "allergen": allergy.allergen,
        "normalized_allergen": allergy.normalized_allergen,
        "severity": allergy.severity,
        "reaction": allergy.reaction,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  UPDATE ALLERGY  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.put(
    "/me/allergy/{allergy_id}",
    summary="Update one of the current patient's allergy records",
)
async def update_allergy(
    allergy_id: int,
    body: AllergyUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can update their allergies here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided to update")
    found = await db.update_allergy(allergy_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="Allergy not found")
    log.info("Patient %s updated allergy id=%d", current.sub, allergy_id)
    return {"status": "ok", "message": "Allergy updated successfully"}


# ══════════════════════════════════════════════════════════════════════════════
#  DELETE ALLERGY  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.delete(
    "/me/allergy/{allergy_id}",
    summary="Remove one of the current patient's allergy records",
)
async def delete_allergy(
    allergy_id: int,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can delete their allergies here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    found = await db.delete_allergy(allergy_id)
    if not found:
        raise HTTPException(status_code=404, detail="Allergy not found")
    log.info("Patient %s deleted allergy id=%d", current.sub, allergy_id)
    return {"status": "ok", "message": "Allergy removed successfully"}


# ══════════════════════════════════════════════════════════════════════════════
#  ADD MEDICAL HISTORY  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/me/history",
    status_code=status.HTTP_201_CREATED,
    summary="Add a medical history entry for the current patient",
)
async def add_history(
    body: HistoryAdd,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can add history here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    entry = await db.add_medical_history(
        patient_db_id=patient.id,
        raw_disease=body.raw_disease,
        normalized_disease=body.normalized_disease,
        icd_code=body.icd_code,
        severity=body.severity,
        onset_date=body.onset_date,
        notes=body.notes,
    )
    log.info("Medical history '%s' added for %s", body.raw_disease, current.sub)
    return {
        "id": entry.id,
        "raw_disease": entry.raw_disease,
        "normalized_disease": entry.normalized_disease,
        "icd_code": entry.icd_code,
        "severity": entry.severity,
        "onset_date": entry.onset_date,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  UPDATE MEDICAL HISTORY  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.put(
    "/me/history/{history_id}",
    summary="Update one of the current patient's medical history entries",
)
async def update_history(
    history_id: int,
    body: HistoryUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can update their history here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided to update")
    found = await db.update_medical_history(history_id, **fields)
    if not found:
        raise HTTPException(status_code=404, detail="History entry not found")
    log.info("Patient %s updated history id=%d", current.sub, history_id)
    return {"status": "ok", "message": "History entry updated successfully"}


# ══════════════════════════════════════════════════════════════════════════════
#  DELETE MEDICAL HISTORY  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.delete(
    "/me/history/{history_id}",
    summary="Remove one of the current patient's medical history entries",
)
async def delete_history(
    history_id: int,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can delete their history here")
    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    found = await db.delete_medical_history(history_id)
    if not found:
        raise HTTPException(status_code=404, detail="History entry not found")
    log.info("Patient %s deleted history id=%d", current.sub, history_id)
    return {"status": "ok", "message": "History entry removed successfully"}


# ══════════════════════════════════════════════════════════════════════════════
#  UPDATE PERSONAL DETAILS  (patient only)
# ══════════════════════════════════════════════════════════════════════════════

@router.put(
    "/me/profile",
    summary="Update personal details for the currently logged-in patient",
)
async def update_profile(
    body: ProfileUpdate,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    """
    Allows a patient to edit their own demographic and contact details.
    Only fields provided (non-null) in the request body are updated.
    """
    if current.role != "patient":
        raise HTTPException(status_code=403, detail="Only patients can update their own profile here")

    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient record not found")

    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=422, detail="No fields provided to update")

    # email is returned as an EmailStr object — coerce to plain str for the DB
    if "email" in fields:
        fields["email"] = str(fields["email"])

    await db.update_patient(patient.id, **fields)
    log.info("Patient %s updated profile fields: %s", current.sub, list(fields.keys()))
    return {"status": "ok", "message": "Profile updated successfully"}


# ══════════════════════════════════════════════════════════════════════════════
#  LOGOUT  (stateless)
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/logout", summary="Logout — instructs client to discard tokens")
async def logout(
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    log.info("User %s logged out", current.sub)
    return {
        "status": "ok",
        "message": "Logged out — please discard your tokens on the client.",
    }

"""
MediGraph AI — Database Manager
================================
Async CRUD layer built on SQLAlchemy 2.x async + aiosqlite.

Usage
-----
    from backend.database.db_manager import db

    # application startup
    await db.init()

    # inside a route / agent
    patient = await db.get_patient_by_id("PAT_00291")
    session = await db.create_session(patient_db_id=patient.id, workflow_type="medical_general")
    await db.add_message(session_id=session.id, sender="user", content="I have a fever")

Design notes
------------
- All public methods are async and accept / return ORM objects or plain dicts.
- The module exposes a singleton `db` that is initialised once at startup.
- Heavy joins are kept to dedicated query methods so agents only touch what they need.
- Every write is wrapped in an explicit transaction; reads use autocommit-style sessions.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncGenerator, Optional

from sqlalchemy import select, update, delete, func
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from backend.database.models import (
    Base,
    ChatSession,
    Claim,
    DoctorApproval,
    MedicalHistory,
    Message,
    Patient,
    PatientAllergy,
    PatientVitals,
    Prescription,
    TraceStatus,
    UploadedDocument,
    User,
    UserPatient,
    WorkflowLog,
)

log = logging.getLogger(__name__)


# ── Engine / session factory ───────────────────────────────────────────────────

class DatabaseManager:
    """
    Singleton async database manager.

    Initialise once at application startup with `await db.init(db_url)`.
    All agent/route code then calls methods on the shared `db` instance.
    """

    def __init__(self) -> None:
        self._engine = None
        self._session_factory: Optional[async_sessionmaker] = None

    # ── lifecycle ──────────────────────────────────────────────────────────────

    async def init(self, db_url: str = "sqlite+aiosqlite:///./backend/database/medigraph.db") -> None:
        """Create engine, session factory, and all tables."""
        self._engine = create_async_engine(
            db_url,
            echo=False,                 # set True to log all SQL
            connect_args={"check_same_thread": False},
        )
        self._session_factory = async_sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
            autoflush=False,
        )
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        log.info("Database initialised at %s", db_url)

    async def close(self) -> None:
        if self._engine:
            await self._engine.dispose()

    # ── session context manager ────────────────────────────────────────────────

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Yield an async session with automatic commit / rollback."""
        async with self._session_factory() as s:
            try:
                yield s
                await s.commit()
            except Exception:
                await s.rollback()
                raise


    # ══════════════════════════════════════════════════════════════════════════
    #  PATIENT CRUD
    # ══════════════════════════════════════════════════════════════════════════

    async def create_patient(
        self,
        name: str,
        age: int | None = None,
        gender: str | None = None,
        blood_group: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        address: str | None = None,
        height_cm: float | None = None,
        weight_kg: float | None = None,
        # extended demographics
        date_of_birth: str | None = None,
        occupation: str | None = None,
        marital_status: str | None = None,
        nationality: str | None = None,
        preferred_language: str | None = None,
        # emergency contact
        emergency_contact_name: str | None = None,
        emergency_contact_phone: str | None = None,
        emergency_contact_relation: str | None = None,
        # lifestyle
        smoking_status: str | None = None,
        alcohol_use: str | None = None,
        activity_level: str | None = None,
        diet_type: str | None = None,
        stress_level: str | None = None,
        # insurance / identity
        insurance_provider: str | None = None,
        insurance_id: str | None = None,
        aadhar_last4: str | None = None,
    ) -> Patient:
        """Insert a new patient and return the ORM object."""
        async with self.session() as s:
            patient = Patient(
                name=name,
                age=age,
                gender=gender,
                blood_group=blood_group,
                email=email,
                phone=phone,
                address=address,
                height_cm=height_cm,
                weight_kg=weight_kg,
                date_of_birth=date_of_birth,
                occupation=occupation,
                marital_status=marital_status,
                nationality=nationality,
                preferred_language=preferred_language,
                emergency_contact_name=emergency_contact_name,
                emergency_contact_phone=emergency_contact_phone,
                emergency_contact_relation=emergency_contact_relation,
                smoking_status=smoking_status,
                alcohol_use=alcohol_use,
                activity_level=activity_level,
                diet_type=diet_type,
                stress_level=stress_level,
                insurance_provider=insurance_provider,
                insurance_id=insurance_id,
                aadhar_last4=aadhar_last4,
            )
            if height_cm and weight_kg:
                patient.bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
            s.add(patient)
            await s.flush()          # populate .id before commit
            log.info("Created patient %s (db_id=%s)", patient.patient_id, patient.id)
            return patient

    async def update_patient_about_me(
        self,
        patient_db_id: int,
        about_me: str,
    ) -> None:
        """Update the AI-maintained about_me summary for a patient."""
        async with self.session() as s:
            result = await s.execute(
                select(Patient).where(Patient.id == patient_db_id)
            )
            patient = result.scalar_one_or_none()
            if patient:
                patient.about_me = about_me
                log.info("Updated about_me for patient db_id=%s", patient_db_id)

    async def get_patient_by_db_id(self, patient_db_id: int) -> Patient | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(Patient)
                .where(Patient.id == patient_db_id)
                .options(
                    selectinload(Patient.allergies),
                    selectinload(Patient.vitals),
                    selectinload(Patient.medical_history),
                    selectinload(Patient.prescriptions),
                )
            )
            return result.scalar_one_or_none()

    async def get_patient_by_patient_id(self, patient_id: str) -> Patient | None:
        """Lookup by human-readable ID like PAT_00291."""
        async with self._session_factory() as s:
            result = await s.execute(
                select(Patient)
                .where(Patient.patient_id == patient_id)
                .options(
                    selectinload(Patient.allergies),
                    selectinload(Patient.vitals),
                    selectinload(Patient.medical_history),
                    selectinload(Patient.prescriptions),
                )
            )
            return result.scalar_one_or_none()

    async def list_patients(self, limit: int = 100, offset: int = 0) -> list[Patient]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(Patient).order_by(Patient.created_at.desc()).limit(limit).offset(offset)
            )
            return list(result.scalars().all())

    async def update_patient(self, patient_db_id: int, **fields: Any) -> None:
        async with self.session() as s:
            await s.execute(
                update(Patient).where(Patient.id == patient_db_id).values(**fields)
            )

    # ── allergies ──────────────────────────────────────────────────────────────

    async def add_allergy(
        self,
        patient_db_id: int,
        allergen: str,
        severity: str = "Moderate",
        normalized_allergen: str | None = None,
        reaction: str | None = None,
    ) -> PatientAllergy:
        async with self.session() as s:
            allergy = PatientAllergy(
                patient_id=patient_db_id,
                allergen=allergen,
                normalized_allergen=normalized_allergen or allergen,
                severity=severity,
                reaction=reaction,
            )
            s.add(allergy)
            await s.flush()
            return allergy

    async def get_allergies(self, patient_db_id: int) -> list[PatientAllergy]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(PatientAllergy).where(PatientAllergy.patient_id == patient_db_id)
            )
            return list(result.scalars().all())

    # ── vitals ─────────────────────────────────────────────────────────────────

    async def upsert_vitals(self, patient_db_id: int, **vital_fields: Any) -> PatientVitals:
        """Create or replace the patient's vitals snapshot."""
        async with self.session() as s:
            result = await s.execute(
                select(PatientVitals).where(PatientVitals.patient_id == patient_db_id)
            )
            vitals = result.scalar_one_or_none()
            if vitals:
                for k, v in vital_fields.items():
                    setattr(vitals, k, v)
                vitals.recorded_at = datetime.utcnow()
            else:
                vitals = PatientVitals(patient_id=patient_db_id, **vital_fields)
                s.add(vitals)
            await s.flush()
            return vitals

    # ── medical history ────────────────────────────────────────────────────────

    async def add_medical_history(
        self,
        patient_db_id: int,
        raw_disease: str,
        normalized_disease: str | None = None,
        icd_code: str | None = None,
        severity: str | None = None,
        onset_date: str | None = None,
        notes: str | None = None,
    ) -> MedicalHistory:
        async with self.session() as s:
            entry = MedicalHistory(
                patient_id=patient_db_id,
                raw_disease=raw_disease,
                normalized_disease=normalized_disease or raw_disease,
                icd_code=icd_code,
                severity=severity,
                onset_date=onset_date,
                notes=notes,
            )
            s.add(entry)
            await s.flush()
            return entry

    async def get_medical_history(self, patient_db_id: int) -> list[MedicalHistory]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(MedicalHistory)
                .where(MedicalHistory.patient_id == patient_db_id)
                .order_by(MedicalHistory.created_at.desc())
            )
            return list(result.scalars().all())

    # ── prescriptions ──────────────────────────────────────────────────────────

    async def add_prescription(
        self,
        patient_db_id: int,
        medicine_name: str,
        dosage: str | None = None,
        frequency: str | None = None,
        route: str | None = None,
        prescribed_by: str | None = None,
        normalized_name: str | None = None,
        session_db_id: int | None = None,
        ai_generated: bool = False,
    ) -> Prescription:
        async with self.session() as s:
            rx = Prescription(
                patient_id=patient_db_id,
                session_id=session_db_id,
                medicine_name=medicine_name,
                normalized_name=normalized_name or medicine_name,
                dosage=dosage,
                frequency=frequency,
                route=route,
                prescribed_by=prescribed_by,
                ai_generated=ai_generated,
            )
            s.add(rx)
            await s.flush()
            return rx

    async def get_active_prescriptions(self, patient_db_id: int) -> list[Prescription]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(Prescription)
                .where(Prescription.patient_id == patient_db_id, Prescription.is_active == True)
                .order_by(Prescription.created_at.desc())
            )
            return list(result.scalars().all())


    async def delete_allergy(self, allergy_id: int) -> bool:
        """Delete an allergy by its PK. Returns True if a row was deleted."""
        async with self.session() as s:
            result = await s.execute(
                select(PatientAllergy).where(PatientAllergy.id == allergy_id)
            )
            obj = result.scalar_one_or_none()
            if obj is None:
                return False
            await s.delete(obj)
            return True

    async def update_allergy(self, allergy_id: int, **fields: Any) -> bool:
        """Update allergy fields. Returns True if a row was found."""
        async with self.session() as s:
            result = await s.execute(
                select(PatientAllergy).where(PatientAllergy.id == allergy_id)
            )
            obj = result.scalar_one_or_none()
            if obj is None:
                return False
            for k, v in fields.items():
                setattr(obj, k, v)
            return True

    async def delete_medical_history(self, history_id: int) -> bool:
        """Delete a medical history entry by its PK."""
        async with self.session() as s:
            result = await s.execute(
                select(MedicalHistory).where(MedicalHistory.id == history_id)
            )
            obj = result.scalar_one_or_none()
            if obj is None:
                return False
            await s.delete(obj)
            return True

    async def update_medical_history(self, history_id: int, **fields: Any) -> bool:
        """Update a medical history entry. Returns True if found."""
        async with self.session() as s:
            result = await s.execute(
                select(MedicalHistory).where(MedicalHistory.id == history_id)
            )
            obj = result.scalar_one_or_none()
            if obj is None:
                return False
            for k, v in fields.items():
                setattr(obj, k, v)
            return True

    async def deactivate_prescription(self, prescription_id: int) -> bool:
        """Mark a prescription as inactive (soft-delete)."""
        async with self.session() as s:
            result = await s.execute(
                select(Prescription).where(Prescription.id == prescription_id)
            )
            obj = result.scalar_one_or_none()
            if obj is None:
                return False
            obj.is_active = False
            return True

    async def update_prescription(self, prescription_id: int, **fields: Any) -> bool:
        """Update prescription fields. Returns True if found."""
        async with self.session() as s:
            result = await s.execute(
                select(Prescription).where(Prescription.id == prescription_id)
            )
            obj = result.scalar_one_or_none()
            if obj is None:
                return False
            for k, v in fields.items():
                setattr(obj, k, v)
            return True

    # ══════════════════════════════════════════════════════════════════════════
    #  SESSION CRUD
    # ══════════════════════════════════════════════════════════════════════════

    async def create_session(
        self,
        patient_db_id: int,
        workflow_type: str,
        trace_id: str | None = None,
        agents_total: int = 0,
    ) -> ChatSession:
        async with self.session() as s:
            # auto-generate session_id like CH_1091
            count_result = await s.execute(select(func.count()).select_from(ChatSession))
            count = count_result.scalar_one() + 1
            session_id = f"CH_{1000 + count}"

            chat = ChatSession(
                session_id=session_id,
                patient_id=patient_db_id,
                workflow_type=workflow_type,
                trace_id=trace_id,
                agents_total=agents_total,
            )
            s.add(chat)
            await s.flush()
            log.info("Created session %s for patient_db_id=%s", session_id, patient_db_id)
            return chat

    async def get_session_by_session_id(self, session_id: str) -> ChatSession | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(ChatSession)
                .where(ChatSession.session_id == session_id)
                .options(
                    selectinload(ChatSession.messages),
                    selectinload(ChatSession.documents),
                    selectinload(ChatSession.trace),
                )
            )
            return result.scalar_one_or_none()

    async def get_sessions_for_patient(
        self,
        patient_db_id: int,
        workflow_type: str | None = None,
        limit: int = 50,
    ) -> list[ChatSession]:
        async with self._session_factory() as s:
            q = select(ChatSession).where(ChatSession.patient_id == patient_db_id)
            if workflow_type:
                q = q.where(ChatSession.workflow_type == workflow_type)
            q = q.order_by(ChatSession.created_at.desc()).limit(limit)
            result = await s.execute(q)
            return list(result.scalars().all())

    async def update_session(self, session_db_id: int, **fields: Any) -> None:
        async with self.session() as s:
            await s.execute(
                update(ChatSession).where(ChatSession.id == session_db_id).values(**fields)
            )

    async def update_session_report(
        self,
        session_db_id: int,
        report_content: str,
    ) -> None:
        """Persist the generated clinical report text against the session."""
        async with self.session() as s:
            await s.execute(
                update(ChatSession)
                .where(ChatSession.id == session_db_id)
                .values(report_content=report_content)
            )

    async def complete_session(
        self,
        session_db_id: int,
        summary: str | None = None,
        groq_confidence: float | None = None,
        cohere_confidence: float | None = None,
        final_confidence: float | None = None,
    ) -> None:
        async with self.session() as s:
            await s.execute(
                update(ChatSession)
                .where(ChatSession.id == session_db_id)
                .values(
                    status="completed",
                    summary=summary,
                    groq_confidence=groq_confidence,
                    cohere_confidence=cohere_confidence,
                    final_confidence=final_confidence,
                    completed_at=datetime.utcnow(),
                )
            )

    async def set_session_status(self, session_db_id: int, status: str) -> None:
        """Shortcut to flip session status (e.g. pending_doctor, emergency, failed)."""
        async with self.session() as s:
            await s.execute(
                update(ChatSession)
                .where(ChatSession.id == session_db_id)
                .values(status=status)
            )

    # ══════════════════════════════════════════════════════════════════════════
    #  MESSAGE CRUD
    # ══════════════════════════════════════════════════════════════════════════

    async def add_message(
        self,
        session_db_id: int,
        sender: str,
        content: str,
        agent_name: str | None = None,
        token_count: int | None = None,
        latency_ms: int | None = None,
    ) -> Message:
        async with self.session() as s:
            msg = Message(
                session_id=session_db_id,
                sender=sender,
                content=content,
                agent_name=agent_name,
                token_count=token_count,
                latency_ms=latency_ms,
            )
            s.add(msg)
            await s.flush()
            return msg

    async def get_messages(self, session_db_id: int, limit: int = 100) -> list[Message]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(Message)
                .where(Message.session_id == session_db_id)
                .order_by(Message.timestamp.asc())
                .limit(limit)
            )
            return list(result.scalars().all())

    async def get_recent_messages(
        self, session_db_id: int, n: int = 10
    ) -> list[Message]:
        """Return the last N messages for a session (for context window)."""
        async with self._session_factory() as s:
            result = await s.execute(
                select(Message)
                .where(Message.session_id == session_db_id)
                .order_by(Message.timestamp.desc())
                .limit(n)
            )
            rows = list(result.scalars().all())
            return list(reversed(rows))  # chronological order


    # ══════════════════════════════════════════════════════════════════════════
    #  UPLOADED DOCUMENTS
    # ══════════════════════════════════════════════════════════════════════════

    async def create_document(
        self,
        session_db_id: int,
        original_filename: str,
        stored_path: str,
        file_size_bytes: int | None = None,
        mime_type: str | None = None,
    ) -> UploadedDocument:
        async with self.session() as s:
            doc = UploadedDocument(
                session_id=session_db_id,
                original_filename=original_filename,
                stored_path=stored_path,
                file_size_bytes=file_size_bytes,
                mime_type=mime_type,
            )
            s.add(doc)
            await s.flush()
            return doc

    async def update_document_ocr(
        self,
        doc_db_id: int,
        doc_type: str,
        ocr_status: str,
        extracted_text: str | None = None,
        extracted_entities: dict | None = None,
        normalized_entities: dict | None = None,
    ) -> None:
        async with self.session() as s:
            await s.execute(
                update(UploadedDocument)
                .where(UploadedDocument.id == doc_db_id)
                .values(
                    doc_type=doc_type,
                    ocr_status=ocr_status,
                    extracted_text=extracted_text,
                    extracted_entities=json.dumps(extracted_entities) if extracted_entities else None,
                    normalized_entities=json.dumps(normalized_entities) if normalized_entities else None,
                )
            )

    async def get_documents_for_session(self, session_db_id: int) -> list[UploadedDocument]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(UploadedDocument)
                .where(UploadedDocument.session_id == session_db_id)
                .order_by(UploadedDocument.uploaded_at.asc())
            )
            return list(result.scalars().all())

    async def get_document_by_id(self, document_id: int) -> UploadedDocument | None:
        """Fetch a single uploaded document by its integer PK."""
        async with self._session_factory() as s:
            result = await s.execute(
                select(UploadedDocument).where(UploadedDocument.id == document_id)
            )
            return result.scalar_one_or_none()

    async def delete_session(self, session_db_id: int) -> None:
        """Delete a session and cascade-delete its messages."""
        from sqlalchemy import delete as sql_delete
        async with self.session() as s:
            await s.execute(sql_delete(Message).where(Message.session_id == session_db_id))
            result = await s.execute(sql_delete(ChatSession).where(ChatSession.id == session_db_id))
            await s.commit()

    async def delete_document(self, document_id: int) -> None:
        """Hard-delete an UploadedDocument row by PK."""
        from sqlalchemy import delete as sa_delete
        async with self.session() as s:
            await s.execute(
                sa_delete(UploadedDocument).where(UploadedDocument.id == document_id)
            )


    # ══════════════════════════════════════════════════════════════════════════
    #  CLAIMS CRUD
    # ══════════════════════════════════════════════════════════════════════════

    async def create_claim(
        self,
        patient_db_id: int,
        claim_type: str | None = None,
        description: str | None = None,
        amount: float | None = None,
        hospital_name: str | None = None,
        session_db_id: int | None = None,
    ) -> Claim:
        async with self.session() as s:
            count_result = await s.execute(select(func.count()).select_from(Claim))
            count = count_result.scalar_one() + 1
            claim_id = f"CLM_{str(count).zfill(4)}"

            claim = Claim(
                claim_id=claim_id,
                patient_id=patient_db_id,
                session_id=session_db_id,
                claim_type=claim_type,
                description=description,
                amount=amount,
                hospital_name=hospital_name,
            )
            s.add(claim)
            await s.flush()
            log.info("Created claim %s", claim_id)
            return claim

    async def get_claim_by_claim_id(self, claim_id: str) -> Claim | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(Claim).where(Claim.claim_id == claim_id)
            )
            return result.scalar_one_or_none()

    async def get_claims_for_patient(
        self, patient_db_id: int, limit: int = 50
    ) -> list[Claim]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(Claim)
                .where(Claim.patient_id == patient_db_id)
                .order_by(Claim.filed_at.desc())
                .limit(limit)
            )
            return list(result.scalars().all())

    async def update_claim(self, claim_db_id: int, **fields: Any) -> None:
        async with self.session() as s:
            await s.execute(
                update(Claim).where(Claim.id == claim_db_id).values(**fields)
            )

    async def resolve_claim(
        self,
        claim_db_id: int,
        status: str,
        groq_relevancy: float | None = None,
        cohere_relevancy: float | None = None,
        final_relevancy: float | None = None,
        fraud_score: float | None = None,
        fraud_risk: str | None = None,
        policy_clause_matched: str | None = None,
        rejection_reason: str | None = None,
    ) -> None:
        async with self.session() as s:
            await s.execute(
                update(Claim)
                .where(Claim.id == claim_db_id)
                .values(
                    status=status,
                    groq_relevancy=groq_relevancy,
                    cohere_relevancy=cohere_relevancy,
                    final_relevancy=final_relevancy,
                    fraud_score=fraud_score,
                    fraud_risk=fraud_risk,
                    policy_clause_matched=policy_clause_matched,
                    rejection_reason=rejection_reason,
                    resolved_at=datetime.utcnow(),
                )
            )


    # ══════════════════════════════════════════════════════════════════════════
    #  WORKFLOW LOGS
    # ══════════════════════════════════════════════════════════════════════════

    async def log_agent_start(
        self,
        session_db_id: int,
        agent_name: str,
        trace_id: str | None = None,
        node_name: str | None = None,
        input_summary: str | None = None,
        llm_provider: str | None = None,
    ) -> WorkflowLog:
        async with self.session() as s:
            entry = WorkflowLog(
                session_id=session_db_id,
                trace_id=trace_id,
                agent_name=agent_name,
                node_name=node_name,
                input_summary=input_summary,
                llm_provider=llm_provider,
                status="running",
            )
            s.add(entry)
            await s.flush()
            return entry

    async def log_agent_complete(
        self,
        log_db_id: int,
        output_summary: str | None = None,
        latency_ms: int | None = None,
        token_usage: int | None = None,
        status: str = "completed",
        error_message: str | None = None,
    ) -> None:
        async with self.session() as s:
            await s.execute(
                update(WorkflowLog)
                .where(WorkflowLog.id == log_db_id)
                .values(
                    output_summary=output_summary,
                    latency_ms=latency_ms,
                    token_usage=token_usage,
                    status=status,
                    error_message=error_message,
                    completed_at=datetime.utcnow(),
                )
            )

    async def get_logs_for_session(self, session_db_id: int) -> list[WorkflowLog]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(WorkflowLog)
                .where(WorkflowLog.session_id == session_db_id)
                .order_by(WorkflowLog.started_at.asc())
            )
            return list(result.scalars().all())


    # ══════════════════════════════════════════════════════════════════════════
    #  TRACE STATUS
    # ══════════════════════════════════════════════════════════════════════════

    async def create_trace(
        self,
        session_db_id: int,
        trace_id: str,
        workflow_stage: str | None = None,
    ) -> TraceStatus:
        async with self.session() as s:
            # Guard against UNIQUE constraint on session_id — return existing if present
            existing = await s.scalar(
                select(TraceStatus).where(TraceStatus.session_id == session_db_id)
            )
            if existing:
                return existing
            trace = TraceStatus(
                session_id=session_db_id,
                trace_id=trace_id,
                workflow_stage=workflow_stage,
                overall_status="running",
                steps_json="[]",
            )
            s.add(trace)
            await s.flush()
            return trace

    async def get_trace_by_trace_id(self, trace_id: str) -> TraceStatus | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(TraceStatus).where(TraceStatus.trace_id == trace_id)
            )
            return result.scalar_one_or_none()

    async def append_trace_step(
        self,
        trace_id: str,
        agent: str,
        status: str,
        latency_ms: int | None = None,
    ) -> None:
        """
        Append one step to the trace's steps_json array.
        Steps are read-modify-written; use only from a single async worker
        per session to avoid races.
        """
        async with self.session() as s:
            result = await s.execute(
                select(TraceStatus).where(TraceStatus.trace_id == trace_id)
            )
            trace = result.scalar_one_or_none()
            if not trace:
                return
            steps: list[dict] = json.loads(trace.steps_json or "[]")
            steps.append(
                {
                    "agent_name": agent,   # node key  e.g. "router"
                    "agent":      agent,   # kept for backwards compat
                    "status":     status,
                    "ts":         datetime.utcnow().isoformat(),
                    "latency_ms": latency_ms,
                }
            )
            trace.steps_json = json.dumps(steps)
            trace.current_agent = agent
            trace.updated_at = datetime.utcnow()

    async def update_trace_status(
        self,
        trace_id: str,
        overall_status: str,
        workflow_stage: str | None = None,
        routing_decision: str | None = None,
    ) -> None:
        async with self.session() as s:
            values: dict[str, Any] = {
                "overall_status": overall_status,
                "updated_at": datetime.utcnow(),
            }
            if workflow_stage:
                values["workflow_stage"] = workflow_stage
            if routing_decision:
                values["routing_decision"] = routing_decision
            if overall_status == "completed":
                values["completed_at"] = datetime.utcnow()
            await s.execute(
                update(TraceStatus).where(TraceStatus.trace_id == trace_id).values(**values)
            )

    async def get_trace_steps(self, trace_id: str) -> list[dict]:
        """Return the list of executed steps as Python dicts."""
        async with self._session_factory() as s:
            result = await s.execute(
                select(TraceStatus.steps_json).where(TraceStatus.trace_id == trace_id)
            )
            row = result.scalar_one_or_none()
            return json.loads(row or "[]")

    async def reset_trace_steps(self, trace_id: str) -> None:
        """Clear steps_json and reset agent/stage fields at the start of a new workflow run."""
        async with self.session() as s:
            await s.execute(
                update(TraceStatus)
                .where(TraceStatus.trace_id == trace_id)
                .values(
                    steps_json="[]",
                    current_agent=None,
                    workflow_stage="initializing",
                    overall_status="running",
                    routing_decision=None,
                    completed_at=None,
                    updated_at=datetime.utcnow(),
                )
            )


    # ══════════════════════════════════════════════════════════════════════════
    #  DOCTOR APPROVALS
    # ══════════════════════════════════════════════════════════════════════════

    async def create_doctor_approval(
        self,
        session_db_id: int,
        reason: str,
        ai_diagnosis_summary: str | None = None,
        groq_confidence: float | None = None,
        cohere_confidence: float | None = None,
        trace_id: str | None = None,
    ) -> DoctorApproval:
        async with self.session() as s:
            # Guard against UNIQUE constraint on session_id — return existing if present
            existing = await s.scalar(
                select(DoctorApproval).where(DoctorApproval.session_id == session_db_id)
            )
            if existing:
                log.debug(
                    "Doctor approval already exists for session_db_id=%s (id=%s) — reusing",
                    session_db_id, existing.id,
                )
                return existing
            approval = DoctorApproval(
                session_id=session_db_id,
                trace_id=trace_id,
                reason=reason,
                ai_diagnosis_summary=ai_diagnosis_summary,
                groq_confidence=groq_confidence,
                cohere_confidence=cohere_confidence,
                status="pending",
            )
            s.add(approval)
            await s.flush()
            log.info("Doctor approval created for session_db_id=%s", session_db_id)
            return approval

    async def resolve_doctor_approval(
        self,
        session_db_id: int,
        decision: str,
        reviewer_name: str | None = None,
        reviewer_notes: str | None = None,
    ) -> None:
        """Decision: approved | rejected | escalated."""
        async with self.session() as s:
            await s.execute(
                update(DoctorApproval)
                .where(DoctorApproval.session_id == session_db_id)
                .values(
                    status=decision,
                    reviewer_name=reviewer_name,
                    reviewer_notes=reviewer_notes,
                    reviewed_at=datetime.utcnow(),
                )
            )

    async def get_pending_approvals(self) -> list[DoctorApproval]:
        async with self._session_factory() as s:
            result = await s.execute(
                select(DoctorApproval)
                .where(DoctorApproval.status == "pending")
                .order_by(DoctorApproval.created_at.asc())
            )
            return list(result.scalars().all())

    async def get_approval_for_session(self, session_db_id: int) -> DoctorApproval | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(DoctorApproval).where(DoctorApproval.session_id == session_db_id)
            )
            return result.scalar_one_or_none()


    # ══════════════════════════════════════════════════════════════════════════
    #  ANALYTICS / SUMMARY HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    async def get_dashboard_kpis(self) -> dict[str, Any]:
        """
        Return a dict of KPI values used by the dashboard endpoint.
        Single query pass across all relevant tables.
        """
        async with self._session_factory() as s:
            # sessions
            total_sessions = (await s.execute(select(func.count()).select_from(ChatSession))).scalar_one()
            completed_sessions = (
                await s.execute(
                    select(func.count()).select_from(ChatSession).where(ChatSession.status == "completed")
                )
            ).scalar_one()
            emergency_sessions = (
                await s.execute(
                    select(func.count()).select_from(ChatSession).where(ChatSession.status == "emergency")
                )
            ).scalar_one()
            pending_doctor = (
                await s.execute(
                    select(func.count()).select_from(DoctorApproval).where(DoctorApproval.status == "pending")
                )
            ).scalar_one()

            # claims
            total_claims = (await s.execute(select(func.count()).select_from(Claim))).scalar_one()
            approved_claims = (
                await s.execute(
                    select(func.count()).select_from(Claim).where(Claim.status == "approved")
                )
            ).scalar_one()
            pending_claims = (
                await s.execute(
                    select(func.count()).select_from(Claim).where(Claim.status == "pending_manual")
                )
            ).scalar_one()
            fraud_claims = (
                await s.execute(
                    select(func.count()).select_from(Claim).where(Claim.status == "fraud_flagged")
                )
            ).scalar_one()
            avg_amount = (
                await s.execute(select(func.avg(Claim.amount)).select_from(Claim))
            ).scalar_one()

            # docs
            total_docs = (await s.execute(select(func.count()).select_from(UploadedDocument))).scalar_one()

            # confidence avg
            avg_confidence = (
                await s.execute(
                    select(func.avg(ChatSession.final_confidence))
                    .select_from(ChatSession)
                    .where(ChatSession.final_confidence.isnot(None))
                )
            ).scalar_one()

        return {
            "total_sessions": total_sessions,
            "completed_sessions": completed_sessions,
            "emergency_sessions": emergency_sessions,
            "pending_doctor_approvals": pending_doctor,
            "total_claims": total_claims,
            "approved_claims": approved_claims,
            "pending_claims": pending_claims,
            "fraud_claims": fraud_claims,
            "avg_claim_amount": round(avg_amount or 0, 2),
            "total_documents_processed": total_docs,
            "avg_confidence_score": round(avg_confidence or 0, 1),
        }

    async def get_patient_full_context(self, patient_db_id: int) -> dict[str, Any]:
        """
        Return everything about a patient in one call.
        Used by the Patient History Retrieval Agent.
        """
        patient = await self.get_patient_by_db_id(patient_db_id)
        if not patient:
            return {}

        allergies = await self.get_allergies(patient_db_id)
        history = await self.get_medical_history(patient_db_id)
        prescriptions = await self.get_active_prescriptions(patient_db_id)
        sessions = await self.get_sessions_for_patient(patient_db_id, limit=20)
        claims = await self.get_claims_for_patient(patient_db_id, limit=20)

        return {
            "patient": {
                "id": patient.patient_id,
                "name": patient.name,
                "age": patient.age,
                "gender": patient.gender,
                "blood_group": patient.blood_group,
                "bmi": patient.bmi,
                "height_cm": patient.height_cm,
                "weight_kg": patient.weight_kg,
                # extended demographics
                "date_of_birth": patient.date_of_birth,
                "occupation": patient.occupation,
                "marital_status": patient.marital_status,
                "nationality": patient.nationality,
                "preferred_language": patient.preferred_language,
                # emergency contact
                "emergency_contact_name": patient.emergency_contact_name,
                "emergency_contact_phone": patient.emergency_contact_phone,
                "emergency_contact_relation": patient.emergency_contact_relation,
                # lifestyle
                "smoking_status": patient.smoking_status,
                "alcohol_use": patient.alcohol_use,
                "activity_level": patient.activity_level,
                "diet_type": patient.diet_type,
                "stress_level": patient.stress_level,
                # insurance
                "insurance_provider": patient.insurance_provider,
                "insurance_id": patient.insurance_id,
                # about me
                "about_me": patient.about_me,
            },
            "vitals": {
                "blood_pressure": (
                    f"{patient.vitals.blood_pressure_systolic}/{patient.vitals.blood_pressure_diastolic}"
                    if patient.vitals else None
                ),
                "heart_rate": patient.vitals.heart_rate if patient.vitals else None,
                "spo2": patient.vitals.spo2 if patient.vitals else None,
                "temperature_f": patient.vitals.temperature_f if patient.vitals else None,
                "blood_sugar_fbs": patient.vitals.blood_sugar_fbs if patient.vitals else None,
                "cholesterol": patient.vitals.cholesterol if patient.vitals else None,
            },
            "allergies": [
                {
                    "allergen": a.normalized_allergen or a.allergen,
                    "severity": a.severity,
                    "reaction": a.reaction,
                }
                for a in allergies
            ],
            "medical_history": [
                {
                    "disease": h.normalized_disease or h.raw_disease,
                    "icd_code": h.icd_code,
                    "severity": h.severity,
                    "onset": h.onset_date,
                    "resolved": h.resolved,
                }
                for h in history
            ],
            "active_prescriptions": [
                {
                    "medicine": p.normalized_name or p.medicine_name,
                    "dosage": p.dosage,
                    "frequency": p.frequency,
                    "route": p.route,
                }
                for p in prescriptions
            ],
            "recent_sessions": [
                {
                    "session_id": s.session_id,
                    "workflow_type": s.workflow_type,
                    "status": s.status,
                    "confidence": s.final_confidence,
                    "created_at": s.created_at.isoformat(),
                }
                for s in sessions
            ],
            "recent_claims": [
                {
                    "claim_id": c.claim_id,
                    "type": c.claim_type,
                    "amount": c.amount,
                    "status": c.status,
                    "fraud_risk": c.fraud_risk,
                }
                for c in claims
            ],
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  USER CRUD  (persistent auth with roles)
    # ══════════════════════════════════════════════════════════════════════════

    async def create_user(
        self,
        username: str,
        hashed_password: str,
        role: str = "patient",
        full_name: str | None = None,
        email: str | None = None,
        patient_fk: int | None = None,
    ) -> User:
        """Insert a new User record and return it."""
        async with self.session() as s:
            user = User(
                username=username,
                hashed_password=hashed_password,
                role=role,
                full_name=full_name,
                email=email,
                patient_fk=patient_fk,
                is_active=True,
            )
            s.add(user)
            await s.flush()
            log.info("Created user %s [role=%s]", username, role)
            return user

    async def get_user_by_username(self, username: str) -> User | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(User).where(User.username == username)
            )
            return result.scalar_one_or_none()

    async def get_user_by_id(self, user_id: int) -> User | None:
        async with self._session_factory() as s:
            result = await s.execute(
                select(User).where(User.id == user_id)
            )
            return result.scalar_one_or_none()

    async def list_users(
        self,
        role: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[User]:
        async with self._session_factory() as s:
            q = select(User).order_by(User.created_at.desc()).limit(limit).offset(offset)
            if role:
                q = q.where(User.role == role)
            result = await s.execute(q)
            return list(result.scalars().all())

    async def update_user(self, user_id: int, **fields: Any) -> None:
        async with self.session() as s:
            await s.execute(
                update(User).where(User.id == user_id).values(**fields)
            )

    async def deactivate_user(self, user_id: int) -> None:
        await self.update_user(user_id, is_active=False)

    # ── UserPatient mappings ──────────────────────────────────────────────────

    async def assign_patient_to_user(
        self, user_id: int, patient_db_id: int
    ) -> UserPatient:
        """Map a doctor/admin user to a patient (idempotent)."""
        async with self._session_factory() as s:
            existing = await s.execute(
                select(UserPatient).where(
                    UserPatient.user_id == user_id,
                    UserPatient.patient_id == patient_db_id,
                )
            )
            row = existing.scalar_one_or_none()
            if row:
                return row

        async with self.session() as s:
            mapping = UserPatient(user_id=user_id, patient_id=patient_db_id)
            s.add(mapping)
            await s.flush()
            return mapping

    async def assign_all_patients_to_user(self, user_id: int) -> int:
        """Assign every existing patient to a user. Returns count assigned."""
        async with self._session_factory() as s:
            result = await s.execute(select(Patient.id))
            patient_ids = [row[0] for row in result.fetchall()]

        count = 0
        for pid in patient_ids:
            await self.assign_patient_to_user(user_id, pid)
            count += 1
        log.info("Assigned %d patients to user_id=%d", count, user_id)
        return count

    async def get_patients_for_user(self, user_id: int) -> list[Patient]:
        """Return all patients assigned to a doctor/admin user."""
        async with self._session_factory() as s:
            result = await s.execute(
                select(Patient)
                .join(UserPatient, UserPatient.patient_id == Patient.id)
                .where(UserPatient.user_id == user_id)
                .order_by(Patient.created_at.desc())
            )
            return list(result.scalars().all())

    async def get_pending_approvals_with_context(
        self,
    ) -> list[dict[str, Any]]:
        """Return pending doctor approvals with enriched session + patient data."""
        async with self._session_factory() as s:
            result = await s.execute(
                select(DoctorApproval)
                .options(
                    selectinload(DoctorApproval.session).selectinload(ChatSession.patient),
                )
                .where(DoctorApproval.status == "pending")
                .order_by(DoctorApproval.created_at.asc())
            )
            approvals = list(result.scalars().all())

        out = []
        for a in approvals:
            session = a.session
            patient = session.patient if session else None
            out.append(
                {
                    "approval_id": a.id,
                    "session_id": session.session_id if session else None,
                    "trace_id": a.trace_id,
                    "reason": a.reason,
                    "ai_diagnosis_summary": a.ai_diagnosis_summary,
                    "groq_confidence": a.groq_confidence,
                    "cohere_confidence": a.cohere_confidence,
                    "status": a.status,
                    "created_at": a.created_at.isoformat(),
                    "patient": {
                        "patient_id": patient.patient_id if patient else None,
                        "name": patient.name if patient else None,
                        "age": patient.age if patient else None,
                        "gender": patient.gender if patient else None,
                    } if patient else None,
                    "workflow_type": session.workflow_type if session else None,
                    "session_status": session.status if session else None,
                }
            )
        return out


# ── Module-level singleton ─────────────────────────────────────────────────────
db = DatabaseManager()

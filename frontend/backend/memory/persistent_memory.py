"""
MediGraph AI — Persistent Memory
==================================
SQLite-backed long-term memory layer for patient data.

Responsibilities
----------------
- Provide a clean, agent-friendly API over db_manager for reading patient context
- Build structured prompt-injectable memory blocks for LLM consumption
- Cache frequently accessed patient data in-process to reduce DB round trips
- Supply the Patient History Retrieval Agent with a single call that returns
  everything it needs: demographics, vitals, allergies, history, prescriptions,
  recent sessions, recent claims
- Write back normalized data produced by agents (normalized diseases, allergens,
  prescriptions) to SQLite via db_manager

Design
------
PersistentMemory wraps db_manager.  It does NOT duplicate DB logic —
it adds caching, prompt formatting, and agent-specific convenience methods.

Cache strategy: simple TTL dict per patient_db_id.  TTL = 60 seconds.
Cache is invalidated on any write operation for that patient.

Usage
-----
    from backend.memory.persistent_memory import persistent_mem

    # in the Patient History Retrieval Agent
    context = await persistent_mem.get_patient_context("PAT_00291")
    prompt_block = persistent_mem.format_for_prompt(context)

    # write back a normalized allergy after Validation Agent runs
    await persistent_mem.save_normalized_allergy(
        patient_id="PAT_00291",
        allergen="Penicillin",
        normalized="Penicillin",
        severity="Severe",
        reaction="Anaphylaxis",
    )
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

log = logging.getLogger("medigraph.persistent_memory")

# ── TTL cache entry ────────────────────────────────────────────────────────────

_CACHE_TTL_SECONDS = 60


class _CacheEntry:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.ts = time.monotonic()

    def is_fresh(self) -> bool:
        return (time.monotonic() - self.ts) < _CACHE_TTL_SECONDS


# ══════════════════════════════════════════════════════════════════════════════
#  PERSISTENT MEMORY
# ══════════════════════════════════════════════════════════════════════════════

class PersistentMemory:
    """
    Agent-friendly wrapper over db_manager that provides:
    - Cached patient context retrieval
    - Prompt-ready memory block formatting
    - Convenience write methods for agent output persistence
    """

    def __init__(self) -> None:
        self._cache: dict[str, _CacheEntry] = {}

    # ── cache helpers ─────────────────────────────────────────────────────────

    def _cache_get(self, patient_id: str) -> Optional[dict[str, Any]]:
        entry = self._cache.get(patient_id)
        if entry and entry.is_fresh():
            return entry.data
        return None

    def _cache_set(self, patient_id: str, data: dict[str, Any]) -> None:
        self._cache[patient_id] = _CacheEntry(data)

    def _cache_invalidate(self, patient_id: str) -> None:
        self._cache.pop(patient_id, None)

    # ══════════════════════════════════════════════════════════════════════════
    #  READ — PATIENT CONTEXT
    # ══════════════════════════════════════════════════════════════════════════

    async def get_patient_context(self, patient_id: str) -> dict[str, Any]:
        """
        Return the full patient context dict (demographics, vitals, allergies,
        medical history, active prescriptions, recent sessions, recent claims).

        Results are cached for CACHE_TTL_SECONDS to avoid repeated DB hits
        within the same workflow execution.

        Returns empty dict if patient not found.
        """
        cached = self._cache_get(patient_id)
        if cached is not None:
            log.debug("Persistent memory cache HIT for %s", patient_id)
            return cached

        from backend.database.db_manager import db  # lazy import

        patient = await db.get_patient_by_patient_id(patient_id)
        if not patient:
            log.warning("Patient %s not found in persistent memory", patient_id)
            return {}

        data = await db.get_patient_full_context(patient.id)
        self._cache_set(patient_id, data)
        log.debug("Persistent memory cache MISS — loaded from DB for %s", patient_id)
        return data

    async def get_allergies(self, patient_id: str) -> list[dict[str, Any]]:
        """Return just the allergy list for a patient."""
        ctx = await self.get_patient_context(patient_id)
        return ctx.get("allergies", [])

    async def get_active_prescriptions(self, patient_id: str) -> list[dict[str, Any]]:
        """Return active prescriptions for drug interaction checking."""
        ctx = await self.get_patient_context(patient_id)
        return ctx.get("active_prescriptions", [])

    async def get_vitals(self, patient_id: str) -> dict[str, Any]:
        """Return latest vitals snapshot."""
        ctx = await self.get_patient_context(patient_id)
        return ctx.get("vitals", {})

    async def get_medical_history(self, patient_id: str) -> list[dict[str, Any]]:
        """Return normalized disease history list."""
        ctx = await self.get_patient_context(patient_id)
        return ctx.get("medical_history", [])

    async def get_recent_sessions(
        self, patient_id: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Return the most recent session summaries."""
        ctx = await self.get_patient_context(patient_id)
        sessions = ctx.get("recent_sessions", [])
        return sessions[:limit]

    # ══════════════════════════════════════════════════════════════════════════
    #  PROMPT FORMATTING
    # ══════════════════════════════════════════════════════════════════════════

    def format_for_prompt(self, context: dict[str, Any]) -> str:
        """
        Convert a patient context dict into a structured, LLM-readable
        memory block.  This is injected at the top of every medical agent
        system prompt so the LLM always has full patient awareness.

        Example output
        --------------
        === PATIENT MEMORY ===
        Name: Aryan Kumar | Age: 34 | Gender: Male | Blood Group: B+
        BMI: 26.4 | Height: 172cm | Weight: 78kg

        VITALS:
          Blood Pressure : 138/88 mmHg  ⚠ Elevated
          Heart Rate     : 76 bpm
          SpO2           : 98%
          Temperature    : 98.6°F
          Blood Sugar    : 148 mg/dL  ⚠ Elevated
          Cholesterol    : 212 mg/dL  ⚠ Borderline

        KNOWN ALLERGIES (CRITICAL):
          ⛔ Penicillin — Severe (Anaphylaxis)
          ⛔ Sulfa Drugs — Moderate (Rash)

        MEDICAL HISTORY:
          • Type 2 Diabetes — Since 2018 (Active)
          • Hypertension — Since 2020 (Active)
          • Appendectomy — 2015 (Resolved)

        ACTIVE MEDICATIONS:
          • Metformin 500mg — Twice daily (Oral)
          • Amlodipine 5mg — Once daily (Oral)
        ======================
        """
        if not context:
            return "=== PATIENT MEMORY ===\nNo patient data available.\n======================"

        p = context.get("patient", {})
        v = context.get("vitals", {})
        allergies = context.get("allergies", [])
        history = context.get("medical_history", [])
        prescriptions = context.get("active_prescriptions", [])
        recent_sessions = context.get("recent_sessions", [])

        lines: list[str] = ["=== PATIENT MEMORY ==="]

        # demographics
        lines.append(
            f"Name: {p.get('name', 'Unknown')} | "
            f"Age: {p.get('age', 'N/A')} | "
            f"Gender: {p.get('gender', 'N/A')} | "
            f"Blood Group: {p.get('blood_group', 'N/A')}"
        )
        if p.get("bmi"):
            lines.append(
                f"BMI: {p['bmi']} | "
                f"Height: {p.get('height_cm', 'N/A')}cm | "
                f"Weight: {p.get('weight_kg', 'N/A')}kg"
            )

        # extended demographics
        extra_demo: list[str] = []
        if p.get("date_of_birth"):
            extra_demo.append(f"DOB: {p['date_of_birth']}")
        if p.get("occupation"):
            extra_demo.append(f"Occupation: {p['occupation']}")
        if p.get("marital_status"):
            extra_demo.append(f"Marital: {p['marital_status']}")
        if p.get("nationality"):
            extra_demo.append(f"Nationality: {p['nationality']}")
        if p.get("preferred_language"):
            extra_demo.append(f"Language: {p['preferred_language']}")
        if extra_demo:
            lines.append(" | ".join(extra_demo))

        # insurance
        if p.get("insurance_provider") or p.get("insurance_id"):
            ins = f"Insurance: {p.get('insurance_provider', 'N/A')}"
            if p.get("insurance_id"):
                ins += f" (ID: {p['insurance_id']})"
            lines.append(ins)

        # lifestyle
        lifestyle: list[str] = []
        if p.get("smoking_status"):
            lifestyle.append(f"Smoking: {p['smoking_status']}")
        if p.get("alcohol_use"):
            lifestyle.append(f"Alcohol: {p['alcohol_use']}")
        if p.get("activity_level"):
            lifestyle.append(f"Activity: {p['activity_level']}")
        if p.get("diet_type"):
            lifestyle.append(f"Diet: {p['diet_type']}")
        if p.get("stress_level"):
            lifestyle.append(f"Stress: {p['stress_level']}")
        if lifestyle:
            lines.append("\nLIFESTYLE:\n  " + " | ".join(lifestyle))

        # about me (AI-maintained)
        if p.get("about_me"):
            lines.append(f"\nABOUT PATIENT:\n  {p['about_me']}")

        # vitals
        if any(v.values()):
            lines.append("\nVITALS:")
            bp = v.get("blood_pressure")
            if bp:
                flag = "  ⚠ Elevated" if self._bp_elevated(bp) else ""
                lines.append(f"  Blood Pressure : {bp} mmHg{flag}")
            if v.get("heart_rate"):
                lines.append(f"  Heart Rate     : {v['heart_rate']} bpm")
            if v.get("spo2"):
                flag = "  ⚠ Low" if float(v["spo2"]) < 95 else ""
                lines.append(f"  SpO2           : {v['spo2']}%{flag}")
            if v.get("temperature_f"):
                flag = "  ⚠ Fever" if float(v["temperature_f"]) > 99.5 else ""
                lines.append(f"  Temperature    : {v['temperature_f']}°F{flag}")
            if v.get("blood_sugar_fbs"):
                flag = "  ⚠ Elevated" if float(v["blood_sugar_fbs"]) > 100 else ""
                lines.append(f"  Blood Sugar    : {v['blood_sugar_fbs']} mg/dL{flag}")
            if v.get("cholesterol"):
                flag = "  ⚠ Borderline" if float(v["cholesterol"]) >= 200 else ""
                lines.append(f"  Cholesterol    : {v['cholesterol']} mg/dL{flag}")

        # allergies — always show, critical safety info
        if allergies:
            lines.append("\nKNOWN ALLERGIES (CRITICAL — NEVER PRESCRIBE THESE):")
            for a in allergies:
                reaction = f" ({a.get('reaction')})" if a.get("reaction") else ""
                lines.append(
                    f"  ⛔ {a.get('allergen', 'Unknown')} — "
                    f"{a.get('severity', 'Unknown')}{reaction}"
                )
        else:
            lines.append("\nKNOWN ALLERGIES: None recorded")

        # medical history
        if history:
            lines.append("\nMEDICAL HISTORY:")
            for h in history:
                resolved = " (Resolved)" if h.get("resolved") else " (Active)"
                onset = f" — {h['onset']}" if h.get("onset") else ""
                lines.append(
                    f"  • {h.get('disease', 'Unknown')}{onset}{resolved}"
                )

        # active medications
        if prescriptions:
            lines.append("\nACTIVE MEDICATIONS:")
            for rx in prescriptions:
                route = f" ({rx.get('route')})" if rx.get("route") else ""
                lines.append(
                    f"  • {rx.get('medicine', 'Unknown')} "
                    f"{rx.get('dosage', '')} — "
                    f"{rx.get('frequency', '')}{route}"
                )

        # recent session summaries (last 3, for chat context)
        completed_sessions = [
            s for s in recent_sessions
            if s.get("status") in ("completed", "pending_doctor")
        ][:3]
        if completed_sessions:
            lines.append("\nRECENT CONSULTATIONS:")
            for s in completed_sessions:
                conf = f" (confidence: {s['confidence']:.0f}%)" if s.get("confidence") else ""
                lines.append(
                    f"  • [{s.get('created_at', '')[:10]}] "
                    f"{s.get('workflow_type', 'unknown')}{conf}"
                )

        lines.append("======================")
        return "\n".join(lines)

    @staticmethod
    def _bp_elevated(bp_str: str) -> bool:
        """Return True if systolic > 130 or diastolic > 85."""
        try:
            parts = bp_str.replace(" ", "").split("/")
            return int(parts[0]) > 130 or int(parts[1]) > 85
        except Exception:
            return False

    def format_allergy_alert(self, allergies: list[dict], medicines: list[str]) -> str:
        """
        Cross-check a list of medicines against known allergies.
        Returns a warning string if any conflict is found, else empty string.
        Used by the Drug Interaction Agent and Guardrails Agent.
        """
        if not allergies or not medicines:
            return ""

        alerts: list[str] = []
        allergens_lower = {
            a.get("allergen", "").lower(): a for a in allergies
        }

        for med in medicines:
            med_lower = med.lower()
            for allergen_lower, allergy_data in allergens_lower.items():
                if allergen_lower in med_lower or med_lower in allergen_lower:
                    alerts.append(
                        f"⛔ ALLERGY CONFLICT: {med} conflicts with known allergy "
                        f"to {allergy_data.get('allergen')} "
                        f"[Severity: {allergy_data.get('severity')}]"
                    )

        return "\n".join(alerts)

    # ══════════════════════════════════════════════════════════════════════════
    #  WRITE — PERSIST AGENT OUTPUTS BACK TO SQLite
    # ══════════════════════════════════════════════════════════════════════════

    async def save_normalized_allergy(
        self,
        patient_id: str,
        allergen: str,
        normalized: str,
        severity: str = "Moderate",
        reaction: Optional[str] = None,
    ) -> None:
        """
        Persist a normalized allergy extracted/confirmed by the Validation Agent.
        Invalidates the patient cache.
        """
        from backend.database.db_manager import db

        patient = await db.get_patient_by_patient_id(patient_id)
        if not patient:
            log.warning("Cannot save allergy — patient %s not found", patient_id)
            return

        await db.add_allergy(
            patient_db_id=patient.id,
            allergen=allergen,
            severity=severity,
            normalized_allergen=normalized,
            reaction=reaction,
        )
        self._cache_invalidate(patient_id)
        log.info("Saved allergy '%s' for patient %s", normalized, patient_id)

    async def save_normalized_disease(
        self,
        patient_id: str,
        raw_disease: str,
        normalized_disease: str,
        icd_code: Optional[str] = None,
        severity: Optional[str] = None,
        onset_date: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> None:
        """
        Persist a normalized disease entry after the Validation Agent runs.
        """
        from backend.database.db_manager import db

        patient = await db.get_patient_by_patient_id(patient_id)
        if not patient:
            return

        await db.add_medical_history(
            patient_db_id=patient.id,
            raw_disease=raw_disease,
            normalized_disease=normalized_disease,
            icd_code=icd_code,
            severity=severity,
            onset_date=onset_date,
            notes=notes,
        )
        self._cache_invalidate(patient_id)
        log.info(
            "Saved disease '%s' → '%s' for patient %s",
            raw_disease, normalized_disease, patient_id,
        )

    async def save_prescription(
        self,
        patient_id: str,
        session_id: str,
        medicine_name: str,
        normalized_name: str,
        dosage: Optional[str] = None,
        frequency: Optional[str] = None,
        route: Optional[str] = None,
        prescribed_by: str = "MediBot AI",
        ai_generated: bool = True,
    ) -> None:
        """
        Persist a prescription suggestion from the Prescription Recommendation Agent.
        """
        from backend.database.db_manager import db

        patient = await db.get_patient_by_patient_id(patient_id)
        if not patient:
            return

        # resolve session db id
        session = await db.get_session_by_session_id(session_id)
        session_db_id = session.id if session else None

        await db.add_prescription(
            patient_db_id=patient.id,
            medicine_name=medicine_name,
            normalized_name=normalized_name,
            dosage=dosage,
            frequency=frequency,
            route=route,
            prescribed_by=prescribed_by,
            session_db_id=session_db_id,
            ai_generated=ai_generated,
        )
        self._cache_invalidate(patient_id)
        log.info(
            "Saved prescription '%s' for patient %s (session %s)",
            normalized_name, patient_id, session_id,
        )

    async def update_vitals(self, patient_id: str, **vital_fields: Any) -> None:
        """
        Update the patient's vitals snapshot after OCR extraction.
        """
        from backend.database.db_manager import db

        patient = await db.get_patient_by_patient_id(patient_id)
        if not patient:
            return

        await db.upsert_vitals(patient.id, **vital_fields)
        self._cache_invalidate(patient_id)
        log.info("Updated vitals for patient %s", patient_id)

    # ══════════════════════════════════════════════════════════════════════════
    #  SAFETY CHECKS (used by Guardrails Agent)
    # ══════════════════════════════════════════════════════════════════════════

    async def check_allergy_conflicts(
        self,
        patient_id: str,
        proposed_medicines: list[str],
    ) -> list[str]:
        """
        Check a list of proposed medicines against the patient's known allergies.
        Returns a list of conflict warning strings (empty if safe).
        """
        allergies = await self.get_allergies(patient_id)
        alert_str = self.format_allergy_alert(allergies, proposed_medicines)
        if not alert_str:
            return []
        return alert_str.strip().split("\n")

    async def has_condition(self, patient_id: str, condition_keyword: str) -> bool:
        """
        Return True if the patient has a disease in their history matching
        the given keyword (case-insensitive).
        Used for context-aware routing — e.g. check if diabetic before
        recommending steroids.
        """
        history = await self.get_medical_history(patient_id)
        kw = condition_keyword.lower()
        for h in history:
            disease = (h.get("disease") or "").lower()
            if kw in disease:
                return True
        return False

    async def is_on_medication(self, patient_id: str, drug_keyword: str) -> bool:
        """
        Return True if the patient has an active prescription matching
        the given drug keyword.
        Used by the Drug Interaction Agent.
        """
        prescriptions = await self.get_active_prescriptions(patient_id)
        kw = drug_keyword.lower()
        for rx in prescriptions:
            medicine = (rx.get("medicine") or "").lower()
            if kw in medicine:
                return True
        return False

    # ══════════════════════════════════════════════════════════════════════════
    #  ABOUT ME — AI-MAINTAINED PATIENT SUMMARY FROM CHAT
    # ══════════════════════════════════════════════════════════════════════════

    async def update_about_me_from_chat(
        self,
        patient_id: str,
        messages: list[dict],
    ) -> str | None:
        """
        Analyse the user messages from a completed chat session and update
        the patient's ``about_me`` text with any new personal/lifestyle
        information mentioned.

        Uses a lightweight Groq LLM call (not a full agent) so it is fast
        and cheap.  Only patient (user) messages are examined — assistant
        messages are ignored.

        Returns the new about_me string, or None if nothing changed.
        """
        # filter to user messages only
        user_texts = [
            m.get("content", "")
            for m in messages
            if m.get("role") == "user" or m.get("sender") == "user"
        ]
        if not user_texts:
            return None

        # load existing about_me
        ctx = await self.get_patient_context(patient_id)
        patient_info = ctx.get("patient", {})
        existing_about_me = patient_info.get("about_me") or ""

        chat_excerpt = "\n".join(f"- {t}" for t in user_texts[:30])  # cap at 30 msgs

        prompt = f"""You are a medical AI assistant. Your job is to extract personal lifestyle and health context from a patient's chat messages and update their profile summary.

EXISTING ABOUT ME:
{existing_about_me if existing_about_me else "(none yet)"}

PATIENT'S CHAT MESSAGES FROM THIS SESSION:
{chat_excerpt}

INSTRUCTIONS:
1. Extract any NEW personal/lifestyle/health facts mentioned (occupation, living situation, stress, habits, family situation, health goals, preferences, etc.).
2. Merge them into the existing About Me without duplicating facts.
3. Keep the result concise — 3 to 6 short sentences in plain English.
4. Do NOT include diagnoses or medical opinions — only self-reported personal context.
5. If there is nothing new to add, return the existing About Me unchanged.
6. Return ONLY the updated About Me text. No preamble or explanation.

UPDATED ABOUT ME:"""

        try:
            from backend.utils.llm_clients import get_groq_client
            client = get_groq_client()
            response = await asyncio.to_thread(
                client.chat.completions.create,
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.2,
            )
            new_about_me = response.choices[0].message.content.strip()
            if not new_about_me or new_about_me == existing_about_me:
                return None

            # persist
            from backend.database.db_manager import db
            patient_row = await db.get_patient_by_patient_id(patient_id)
            if patient_row:
                await db.update_patient_about_me(patient_row.id, new_about_me)
                self._cache_invalidate(patient_id)
                log.info("Updated about_me for patient %s from chat", patient_id)
            return new_about_me

        except Exception as exc:
            log.warning("Failed to update about_me for patient %s: %s", patient_id, exc)
            return None

    # ── cache management ──────────────────────────────────────────────────────

    def clear_cache(self) -> None:
        """Flush the entire in-process cache."""
        self._cache.clear()
        log.info("Persistent memory cache cleared")

    def cache_size(self) -> int:
        return len(self._cache)

    def __repr__(self) -> str:
        return f"<PersistentMemory cache_entries={self.cache_size()}>"


# ── Module-level singleton ─────────────────────────────────────────────────────
persistent_mem = PersistentMemory()

"""
MediGraph AI — Patient History Retrieval Agent
================================================
Runs in parallel with the Shared Document Intelligence Pipeline in
prescription and report workflows.  Runs sequentially after the
Conversation Memory Agent in the general medical workflow.

Responsibilities
----------------
- Retrieve the full structured patient record from SQLite (via PersistentMemory):
    * demographics, vitals, allergies, medical history, active prescriptions
    * recent sessions and claims

- Retrieve semantically relevant past diagnoses from ChromaDB that match
  the current symptoms / query (via SemanticMemory)

- Build a structured clinical summary string injected into every downstream
  medical agent's system prompt

- Surface allergy and drug-interaction warnings as explicit flags in state
  so the Guardrails Agent and Drug Interaction Agent can act on them fast

- Detect if the patient has any chronic conditions (diabetes, hypertension,
  asthma …) that should influence diagnosis routing

- Provide a "recurring symptom" signal: if the patient has presented with
  the same symptom in past sessions, flag it for the Diagnosis Agent

Design
------
- Does NOT call an LLM.  Pure data retrieval + formatting.
- Relies on PersistentMemory's 60-second TTL cache so repeated calls
  within the same workflow are essentially free.
- All failures are caught and logged; the agent always returns partial
  context rather than crashing the workflow.

LangGraph integration
---------------------
Reads from state:
    state["patient_id"]         : str
    state["session_id"]         : str
    state["resolved_input"]     : str   — pronoun-resolved user message
    state["patient_context"]    : dict  — already loaded by Memory Agent
    state["patient_memory_block"]: str  — already formatted by Memory Agent

Writes to state:
    state["history_summary"]         : str   — clinical history narrative
    state["allergy_warnings"]        : list  — conflict strings (may be empty)
    state["has_chronic_condition"]   : bool
    state["chronic_conditions"]      : list[str]
    state["recurring_symptoms"]      : list[str]
    state["past_diagnoses_context"]  : str   — relevant past diagnoses from ChromaDB
    state["active_medications"]      : list[dict]
    state["history_loaded"]          : bool

Usage (standalone)
------------------
    from backend.agents.patient_history_agent import PatientHistoryAgent

    agent = PatientHistoryAgent()
    result = await agent.run(
        patient_id="PAT_00291",
        session_id="CH_1091",
        current_input="I have had fever and chills for 2 days",
        patient_context={},   # pass existing context to skip re-fetch
    )
    print(result["history_summary"])
    print(result["allergy_warnings"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.patient_history_agent import patient_history_node

    graph.add_node("patient_history", patient_history_node)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

log = logging.getLogger("medigraph.patient_history_agent")

# ── Chronic condition keywords (used for routing signals) ────────────────────
CHRONIC_CONDITION_KEYWORDS: list[str] = [
    "diabetes", "diabetic", "hypertension", "blood pressure",
    "asthma", "copd", "thyroid", "hypothyroid", "hyperthyroid",
    "kidney disease", "renal", "liver disease", "hepatitis",
    "heart disease", "cardiac", "epilepsy", "seizure",
    "arthritis", "cancer", "hiv", "aids", "tuberculosis", "tb",
    "anaemia", "anemia", "obesity", "cholesterol",
]

# ── Symptom keywords for recurring-symptom detection ─────────────────────────
COMMON_SYMPTOM_KEYWORDS: list[str] = [
    "fever", "headache", "cough", "cold", "chest pain", "back pain",
    "stomach pain", "abdominal pain", "nausea", "vomiting", "dizziness",
    "fatigue", "weakness", "rash", "swelling", "shortness of breath",
    "sore throat", "joint pain", "muscle pain",
]


# ══════════════════════════════════════════════════════════════════════════════
#  PATIENT HISTORY RETRIEVAL AGENT
# ══════════════════════════════════════════════════════════════════════════════

class PatientHistoryAgent:
    """
    Retrieves and formats the full patient clinical history for use by
    all downstream diagnosis and prescription agents.

    Combines:
      - PersistentMemory (SQLite-backed structured data)
      - SemanticMemory   (ChromaDB past diagnoses matching current symptoms)
    """

    def __init__(self) -> None:
        pass

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        patient_id: str,
        session_id: str,
        current_input: str,
        patient_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Retrieve and format the full patient history.

        Parameters
        ----------
        patient_id      : e.g. "PAT_00291"
        session_id      : e.g. "CH_1091"
        current_input   : The current user message (used for semantic retrieval)
        patient_context : If the Memory Agent already loaded this, pass it in
                          to avoid a redundant DB round-trip.

        Returns
        -------
        dict with history fields written to LangGraph state.
        """
        result: dict[str, Any] = {
            "history_summary": "",
            "allergy_warnings": [],
            "has_chronic_condition": False,
            "chronic_conditions": [],
            "recurring_symptoms": [],
            "past_diagnoses_context": "",
            "active_medications": [],
            "history_loaded": False,
        }

        # ── 1. Load patient context (use cache if already loaded) ─────────────
        ctx = await self._get_patient_context(patient_id, patient_context)
        if not ctx:
            log.warning("PatientHistoryAgent: no context for patient %s", patient_id)
            return result

        # ── 2. Extract structured fields ──────────────────────────────────────
        allergies        = ctx.get("allergies", [])
        medical_history  = ctx.get("medical_history", [])
        prescriptions    = ctx.get("active_prescriptions", [])
        vitals           = ctx.get("vitals", {})
        patient_info     = ctx.get("patient", {})

        # ── 3. Detect chronic conditions ──────────────────────────────────────
        chronic, has_chronic = self._detect_chronic_conditions(medical_history)
        result["chronic_conditions"]    = chronic
        result["has_chronic_condition"] = has_chronic

        # ── 4. Detect recurring symptoms ──────────────────────────────────────
        recurring = self._detect_recurring_symptoms(current_input, medical_history)
        result["recurring_symptoms"] = recurring

        # ── 5. Active medications ─────────────────────────────────────────────
        result["active_medications"] = prescriptions

        # ── 6. Allergy warnings ───────────────────────────────────────────────
        # Extract any medicine names mentioned in the current input and cross-check
        mentioned_drugs = self._extract_drug_mentions(current_input)
        if mentioned_drugs and allergies:
            result["allergy_warnings"] = self._check_allergy_conflicts(
                allergies, mentioned_drugs
            )

        # ── 7. Retrieve semantically relevant past diagnoses from ChromaDB ────
        past_dx_context = await self._retrieve_past_diagnoses(
            patient_id=patient_id,
            current_input=current_input,
        )
        result["past_diagnoses_context"] = past_dx_context

        # ── 8. Build clinical history summary ─────────────────────────────────
        result["history_summary"] = self._build_history_summary(
            patient_info=patient_info,
            vitals=vitals,
            allergies=allergies,
            medical_history=medical_history,
            prescriptions=prescriptions,
            chronic_conditions=chronic,
            recurring_symptoms=recurring,
            allergy_warnings=result["allergy_warnings"],
            past_diagnoses_context=past_dx_context,
        )

        result["history_loaded"] = True

        log.info(
            "Patient history loaded for %s | chronic=%s | allergies=%d | recurring=%s",
            patient_id,
            has_chronic,
            len(allergies),
            recurring,
        )

        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  INTERNAL HELPERS — DATA RETRIEVAL
    # ══════════════════════════════════════════════════════════════════════════

    async def _get_patient_context(
        self,
        patient_id: str,
        existing: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        """
        Return patient context dict.
        Uses the passed-in existing dict (from Memory Agent cache) if non-empty;
        otherwise fetches fresh from PersistentMemory.
        """
        if existing and existing.get("patient"):
            return existing

        try:
            from backend.memory.persistent_memory import persistent_mem  # noqa
            return await persistent_mem.get_patient_context(patient_id)
        except Exception as exc:
            log.error("Failed to fetch patient context for %s: %s", patient_id, exc)
            return None

    async def _retrieve_past_diagnoses(
        self,
        patient_id: str,
        current_input: str,
        n_results: int = 4,
    ) -> str:
        """
        Retrieve semantically similar past diagnoses from ChromaDB.
        Returns a formatted string or empty string if nothing relevant found.
        """
        try:
            from backend.memory.semantic_memory import semantic_mem  # noqa
            return await semantic_mem.get_patient_history_context(
                patient_id=patient_id,
                current_symptoms=self._extract_symptom_keywords(current_input),
                n_results=n_results,
            )
        except Exception as exc:
            log.warning("SemanticMemory retrieval failed: %s", exc)
            return ""

    # ══════════════════════════════════════════════════════════════════════════
    #  INTERNAL HELPERS — ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _detect_chronic_conditions(
        medical_history: list[dict],
    ) -> tuple[list[str], bool]:
        """
        Scan medical history for known chronic condition keywords.
        Returns (list_of_matched_conditions, has_any_chronic).
        """
        found: list[str] = []
        for entry in medical_history:
            disease = (entry.get("disease") or "").lower()
            for kw in CHRONIC_CONDITION_KEYWORDS:
                if kw in disease and kw not in found:
                    found.append(kw)
        return found, len(found) > 0

    @staticmethod
    def _detect_recurring_symptoms(
        current_input: str,
        medical_history: list[dict],
    ) -> list[str]:
        """
        Check if any symptom keywords in the current input also appear
        in the patient's medical history — indicating a recurring symptom.
        """
        input_lower = current_input.lower()
        history_text = " ".join(
            (e.get("disease") or "").lower() for e in medical_history
        )
        recurring: list[str] = []
        for kw in COMMON_SYMPTOM_KEYWORDS:
            if kw in input_lower and kw in history_text:
                recurring.append(kw)
        return recurring

    @staticmethod
    def _extract_symptom_keywords(text: str) -> list[str]:
        """Extract matching symptom keywords from free text."""
        text_lower = text.lower()
        return [kw for kw in COMMON_SYMPTOM_KEYWORDS if kw in text_lower]

    @staticmethod
    def _extract_drug_mentions(text: str) -> list[str]:
        """
        Very lightweight drug name extractor.
        Looks for capitalised words after common drug-signal phrases.
        A full implementation would use the Medical Entity Extraction Agent.
        """
        import re
        # Match words after "take", "using", "prescribed", "on"
        patterns = [
            r"\b(?:take|taking|taken|using|prescribed|on|started)\s+([A-Za-z][a-z]+(?:\s+[A-Za-z][a-z]+)?)",
        ]
        drugs: list[str] = []
        for pat in patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                drug = m.group(1).strip()
                if len(drug) > 3:
                    drugs.append(drug)
        return list(set(drugs))

    @staticmethod
    def _check_allergy_conflicts(
        allergies: list[dict],
        medicines: list[str],
    ) -> list[str]:
        """
        Cross-check a list of medicines against known allergies.
        Returns conflict warning strings.
        """
        conflicts: list[str] = []
        allergens_lower = {
            a.get("allergen", "").lower(): a for a in allergies
        }
        for med in medicines:
            med_lower = med.lower()
            for allergen_lower, allergy_data in allergens_lower.items():
                if allergen_lower in med_lower or med_lower in allergen_lower:
                    conflicts.append(
                        f"⛔ ALLERGY CONFLICT: '{med}' conflicts with known "
                        f"allergy to {allergy_data.get('allergen')} "
                        f"[Severity: {allergy_data.get('severity', 'Unknown')}]"
                    )
        return conflicts

    # ══════════════════════════════════════════════════════════════════════════
    #  HISTORY SUMMARY BUILDER
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_history_summary(
        patient_info: dict,
        vitals: dict,
        allergies: list[dict],
        medical_history: list[dict],
        prescriptions: list[dict],
        chronic_conditions: list[str],
        recurring_symptoms: list[str],
        allergy_warnings: list[str],
        past_diagnoses_context: str,
    ) -> str:
        """
        Build a structured clinical history narrative for injection into
        downstream agent system prompts.

        This is more concise than the full patient_memory_block — it focuses
        on clinically relevant signals for the current interaction.
        """
        lines: list[str] = [
            "=== PATIENT CLINICAL HISTORY ===",
        ]

        # Basic demographics
        name = patient_info.get("name", "Unknown")
        age  = patient_info.get("age", "N/A")
        gender = patient_info.get("gender", "N/A")
        blood_group = patient_info.get("blood_group", "N/A")
        lines.append(f"Patient: {name} | Age: {age} | Gender: {gender} | Blood Group: {blood_group}")

        # Chronic conditions flag
        if chronic_conditions:
            lines.append(
                f"\n⚠ CHRONIC CONDITIONS: {', '.join(chronic_conditions).title()}"
            )

        # Recurring symptom flag
        if recurring_symptoms:
            lines.append(
                f"⚠ RECURRING SYMPTOMS: {', '.join(recurring_symptoms)} "
                f"(seen in previous visits)"
            )

        # Allergy warnings
        if allergy_warnings:
            lines.append("\n" + "\n".join(allergy_warnings))

        # Active medications (compact)
        if prescriptions:
            meds = ", ".join(
                f"{p.get('medicine', '?')} {p.get('dosage', '')}".strip()
                for p in prescriptions[:5]
            )
            lines.append(f"\nActive Medications: {meds}")

        # Medical history (top 5)
        if medical_history:
            lines.append("\nMedical History:")
            for h in medical_history[:5]:
                resolved = " [Resolved]" if h.get("resolved") else " [Active]"
                onset = f" — {h['onset']}" if h.get("onset") else ""
                lines.append(
                    f"  • {h.get('disease', 'Unknown')}{onset}{resolved}"
                )

        # Vitals summary (key values only)
        if any(vitals.values()):
            vlines = []
            if vitals.get("blood_pressure"):
                vlines.append(f"BP: {vitals['blood_pressure']} mmHg")
            if vitals.get("heart_rate"):
                vlines.append(f"HR: {vitals['heart_rate']} bpm")
            if vitals.get("spo2"):
                vlines.append(f"SpO2: {vitals['spo2']}%")
            if vitals.get("blood_sugar_fbs"):
                vlines.append(f"FBS: {vitals['blood_sugar_fbs']} mg/dL")
            if vlines:
                lines.append(f"\nVitals: {' | '.join(vlines)}")

        # Past diagnoses from ChromaDB
        if past_diagnoses_context and "No relevant" not in past_diagnoses_context:
            lines.append(f"\n{past_diagnoses_context}")

        lines.append("================================")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = PatientHistoryAgent()


async def patient_history_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Patient History Retrieval Agent.

    Reads from state:
        state["patient_id"]       : str
        state["session_id"]       : str
        state["resolved_input"]   : str
        state["patient_context"]  : dict  (may already be populated by Memory Agent)

    Writes to state:
        state["history_summary"]        : str
        state["allergy_warnings"]       : list
        state["has_chronic_condition"]  : bool
        state["chronic_conditions"]     : list
        state["recurring_symptoms"]     : list
        state["past_diagnoses_context"] : str
        state["active_medications"]     : list
        state["history_loaded"]         : bool
    """
    patient_id      = state.get("patient_id", "")
    session_id      = state.get("session_id", "")
    resolved_input  = state.get("resolved_input", state.get("user_message", ""))
    patient_context = state.get("patient_context", {})

    if not patient_id:
        log.error("patient_history_node: missing patient_id in state")
        return {**state, "history_loaded": False}

    history_result = await _agent.run(
        patient_id=patient_id,
        session_id=session_id,
        current_input=resolved_input,
        patient_context=patient_context,
    )

    return {**state, **history_result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.patient_history_agent"""
    import os
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")

    from backend.database.db_manager import db  # noqa
    await db.init()

    agent = PatientHistoryAgent()
    result = await agent.run(
        patient_id="PAT_00292",
        session_id="CH_1001",
        current_input="I have fever, headache and my blood sugar seems high",
    )

    print("History loaded      :", result["history_loaded"])
    print("Has chronic         :", result["has_chronic_condition"])
    print("Chronic conditions  :", result["chronic_conditions"])
    print("Recurring symptoms  :", result["recurring_symptoms"])
    print("Allergy warnings    :", result["allergy_warnings"])
    print("Active meds count   :", len(result["active_medications"]))
    print("\nHistory Summary:\n", result["history_summary"])


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

"""
MediGraph AI — Summarization Agent
=====================================
Runs AFTER the Guardrails Agent and BEFORE the Report Generation Agent
in the normal_flow pipeline. Also runs after Human Verification Agent
and Emergency Agent before the Logging Agent.

Responsibilities
----------------
- Produce a concise, structured clinical summary of the entire workflow
  execution for the current session turn
- Generate three distinct summary formats:
    1. patient_summary     — plain-English, warm, non-technical (for the chat UI)
    2. clinician_summary   — structured clinical note for the doctor panel
    3. session_summary     — one-paragraph executive summary stored in the DB
- Extract and consolidate the key outputs from all upstream agents into
  a single coherent narrative
- Format the prescription list cleanly for the patient
- Format recommended tests and next steps into actionable bullet points
- Ensure the summary correctly reflects the final routing decision:
    * emergency      — urgent tone, helpline numbers included
    * doctor_review  — reassuring "under review" message
    * normal_flow    — full diagnosis + prescription summary
- Store the session summary back to the DB via db_manager
- Update the session's SemanticMemory with the diagnosis embedding

Design
------
- Primary LLM : Groq (llama-3.3-70b-versatile) for fast, high-quality summaries
- Falls back to a structured template-based summary if the LLM fails
  so the workflow never produces an empty response
- The patient summary is the value that becomes state["final_response"]
  if not already set by an upstream agent (emergency, human_verification)

LangGraph integration
---------------------
Reads from state:
    state["provisional_diagnosis"]     : str
    state["differential_diagnoses"]    : list[str]
    state["diagnosis_reasoning"]       : str
    state["patient_explanation"]       : str
    state["clinician_summary"]         : str
    state["recommended_tests"]         : list[str]
    state["next_steps"]                : list[str]
    state["prescription_medicines"]    : list[dict]
    state["groq_confidence"]           : float
    state["cohere_confidence"]         : float
    state["final_confidence"]          : float
    state["confidence_agreement"]      : bool
    state["routing_decision"]          : str
    state["emergency_detected"]        : bool
    state["symptoms"]                  : list[str]
    state["severity"]                  : str
    state["onset"]                     : str
    state["allergy_warnings"]          : list[str]
    state["chronic_conditions"]        : list[str]
    state["icd_code"]                  : str | None
    state["standard_treatments"]       : list[str]
    state["interaction_report"]        : str
    state["guardrails_report"]         : str
    state["guardrails_passed"]         : bool
    state["blocked_medicines"]         : list[str]
    state["patient_memory_block"]      : str
    state["patient_context"]           : dict
    state["emergency_patient_message"] : str
    state["emergency_actions"]         : list[str]
    state["emergency_helplines"]       : list[str]
    state["patient_waiting_message"]   : str
    state["doctor_review_priority"]    : str
    state["final_response"]            : str
    state["session_id"]                : str
    state["patient_id"]                : str
    state["session_db_id"]             : int
    state["trace_id"]                  : str | None

Writes to state:
    state["summary"]                   : str   (session summary stored in DB)
    state["patient_summary"]           : str   (patient-facing chat response)
    state["clinician_note"]            : str   (structured clinical note)
    state["final_response"]            : str   (set if not already set)
    state["summarization_done"]        : bool

Usage (standalone)
------------------
    from backend.agents.summarization_agent import SummarizationAgent

    agent = SummarizationAgent()
    result = await agent.run(
        provisional_diagnosis="Viral Fever",
        patient_explanation="You may have viral fever...",
        symptoms=["fever", "chills"],
        severity="moderate",
        routing_decision="normal_flow",
        session_id="CH_1091",
    )
    print(result["patient_summary"])
    print(result["summary"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.summarization_agent import summarization_node

    graph.add_node("summarization", summarization_node)
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.summarization_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS  = 1000


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SummaryOutput:
    """Structured output of the Summarization Agent."""
    patient_summary:  str = ""   # friendly, plain-English for chat UI
    clinician_note:   str = ""   # structured clinical note for doctor panel
    session_summary:  str = ""   # one-paragraph executive summary for DB
    final_response:   str = ""   # becomes state["final_response"] if not set


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

_PATIENT_SUMMARY_SYSTEM = """You are a medical communication specialist for MediGraph AI, an enterprise healthcare platform.

Your job is to write a clear, warm, empathetic summary for the patient explaining their health assessment.

RULES:
- Use simple, non-technical language
- Be reassuring but honest — do NOT overstate certainty
- Always remind the patient to consult a doctor for confirmation
- Include all prescribed medicines with clear instructions
- Include next steps in a simple numbered list
- Keep it under 300 words
- Never use medical jargon without explanation
- Format with clear sections using simple headers

The patient may be anxious — your tone should be calm and supportive."""

_CLINICIAN_SUMMARY_SYSTEM = """You are a clinical documentation specialist for MediGraph AI.

Your job is to write a structured clinical note summarizing the AI-assisted assessment.

FORMAT:
CC: (Chief Complaint)
HPI: (History of Present Illness)
ASSESSMENT: (Provisional Diagnosis with confidence)
DIFFERENTIALS: (list)
PLAN: (investigations + treatment)
AI CONFIDENCE: (Groq / Cohere / Final scores)
SAFETY FLAGS: (allergy warnings, interactions, guardrails issues)
DISPOSITION: (routing decision and reason)

Keep it concise and clinically precise. Use standard medical abbreviations.
Do NOT use markdown headers — use plain text labels as shown above."""


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARIZATION AGENT
# ══════════════════════════════════════════════════════════════════════════════

class SummarizationAgent:
    """
    Generates three distinct summary formats from the full workflow state.

    Uses Groq for high-quality natural language summaries.
    Falls back to structured templates if the LLM is unavailable.
    """

    def __init__(
        self,
        model:       str   = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens:  int   = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self._groq       = None

    def _get_groq(self):
        if self._groq is None:
            try:
                from groq import Groq  # noqa
                self._groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception as exc:
                log.warning("Could not init Groq client: %s", exc)
        return self._groq

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        # Diagnosis fields
        provisional_diagnosis: str                    = "",
        differential_diagnoses: Optional[list[str]]   = None,
        diagnosis_reasoning: str                      = "",
        patient_explanation: str                      = "",
        clinician_summary: str                        = "",
        recommended_tests: Optional[list[str]]        = None,
        next_steps: Optional[list[str]]               = None,
        # Prescription fields
        prescription_medicines: Optional[list[dict]]  = None,
        blocked_medicines: Optional[list[str]]        = None,
        # Confidence fields
        groq_confidence: float                        = 0.0,
        cohere_confidence: float                      = 0.0,
        final_confidence: float                       = 0.0,
        confidence_agreement: bool                    = False,
        # Routing
        routing_decision: str                         = "normal_flow",
        emergency_detected: bool                      = False,
        # Symptom fields
        symptoms: Optional[list[str]]                 = None,
        severity: str                                 = "mild",
        onset: str                                    = "",
        # Patient safety
        allergy_warnings: Optional[list[str]]         = None,
        chronic_conditions: Optional[list[str]]       = None,
        # Knowledge
        icd_code: Optional[str]                       = None,
        standard_treatments: Optional[list[str]]      = None,
        # Safety reports
        interaction_report: str                       = "",
        guardrails_report: str                        = "",
        guardrails_passed: bool                       = True,
        # Emergency fields
        emergency_patient_message: str                = "",
        emergency_actions: Optional[list[str]]        = None,
        emergency_helplines: Optional[list[str]]      = None,
        # Doctor review fields
        patient_waiting_message: str                  = "",
        doctor_review_priority: str                   = "",
        # Context
        patient_memory_block: str                     = "",
        patient_context: Optional[dict]               = None,
        existing_final_response: str                  = "",
        # Session
        session_id: str                               = "",
        patient_id: str                               = "",
        session_db_id: Optional[int]                  = None,
        trace_id: Optional[str]                       = None,
        # Document context (FIX: injected from shared_document_pipeline)
        extracted_text: str                           = "",
        doc_summary: str                              = "",
        doc_type: str                                 = "",
        extracted_entities: Optional[dict]            = None,
        workflow_type: str                            = "medical_general",
    ) -> dict[str, Any]:
        """
        Generate all summary formats and persist the session summary.

        Returns
        -------
        dict with summarization fields to merge into LangGraph state.
        """
        differential_diagnoses = differential_diagnoses or []
        recommended_tests      = recommended_tests      or []
        next_steps             = next_steps             or []
        prescription_medicines = prescription_medicines or []
        blocked_medicines      = blocked_medicines      or []
        allergy_warnings       = allergy_warnings       or []
        chronic_conditions     = chronic_conditions     or []
        standard_treatments    = standard_treatments    or []
        emergency_actions      = emergency_actions      or []
        emergency_helplines    = emergency_helplines    or []
        patient_context        = patient_context        or {}

        output = SummaryOutput()

        # ── Route to the correct summary strategy ─────────────────────────────
        if routing_decision == "emergency" or emergency_detected:
            output = self._build_emergency_summary(
                emergency_patient_message = emergency_patient_message,
                emergency_actions         = emergency_actions,
                emergency_helplines       = emergency_helplines,
                symptoms                  = symptoms or [],
                provisional_diagnosis     = provisional_diagnosis,
                session_id                = session_id,
            )

        elif routing_decision == "doctor_review":
            output = self._build_doctor_review_summary(
                patient_waiting_message   = patient_waiting_message,
                provisional_diagnosis     = provisional_diagnosis,
                doctor_review_priority    = doctor_review_priority,
                symptoms                  = symptoms or [],
                final_confidence          = final_confidence,
                session_id                = session_id,
            )

        else:
            # normal_flow — generate full LLM summary
            output = await self._build_normal_summary(
                provisional_diagnosis  = provisional_diagnosis,
                differential_diagnoses = differential_diagnoses,
                patient_explanation    = patient_explanation,
                clinician_summary      = clinician_summary,
                recommended_tests      = recommended_tests,
                next_steps             = next_steps,
                prescription_medicines = prescription_medicines,
                blocked_medicines      = blocked_medicines,
                symptoms               = symptoms or [],
                severity               = severity,
                onset                  = onset,
                allergy_warnings       = allergy_warnings,
                chronic_conditions     = chronic_conditions,
                icd_code               = icd_code,
                groq_confidence        = groq_confidence,
                cohere_confidence      = cohere_confidence,
                final_confidence       = final_confidence,
                confidence_agreement   = confidence_agreement,
                guardrails_passed      = guardrails_passed,
                patient_memory_block   = patient_memory_block,
                diagnosis_reasoning    = diagnosis_reasoning,
                session_id             = session_id,
            )

        # ── FIX: For document-based flows, ensure the response reflects the doc ─
        # When the workflow is prescription/report and the LLM returned a
        # generic "Needs more information" answer (because the diagnosis agent
        # already answered based on the doc), the summarization should surface
        # the document findings in the patient-facing response.
        if (
            workflow_type in ("medical_prescription", "medical_report")
            and (extracted_text or doc_summary)
            and output.patient_summary
            and "needs more information" in output.patient_summary.lower()
        ):
            doc_label = {
                "prescription":    "your prescription",
                "lab_report":      "your lab report",
                "report":          "your medical report",
                "scan":            "your scan/imaging report",
                "discharge_summary": "your discharge summary",
            }.get(doc_type, "your document")

            doc_intro = doc_summary if doc_summary else (extracted_text[:400].strip() + "…")
            output.patient_summary = (
                f"I've reviewed {doc_label}. Here's what I found:\n\n"
                f"{doc_intro}\n\n"
                f"{output.patient_summary}"
            )
            output.final_response = output.patient_summary

        # ── Use existing final_response if upstream already set it ────────────
        if existing_final_response and not output.final_response:
            output.final_response = existing_final_response
        elif not output.final_response:
            output.final_response = output.patient_summary

        # ── Persist session summary to DB ─────────────────────────────────────
        await self._persist_summary(
            session_db_id = session_db_id,
            session_id    = session_id,
            summary       = output.session_summary,
            groq_confidence    = groq_confidence,
            cohere_confidence  = cohere_confidence,
            final_confidence   = final_confidence,
        )

        # ── Store diagnosis in semantic memory ────────────────────────────────
        if provisional_diagnosis and symptoms:
            await self._store_in_semantic_memory(
                patient_id    = patient_id,
                session_id    = session_id,
                diagnosis     = provisional_diagnosis,
                symptoms      = symptoms or [],
                confidence    = final_confidence,
                routing       = routing_decision,
            )

        log.info(
            "Summarization complete | routing=%s | session=%s | summary_len=%d",
            routing_decision,
            session_id,
            len(output.session_summary),
        )

        return {
            "summary":             output.session_summary,
            "patient_summary":     output.patient_summary,
            "clinician_note":      output.clinician_note,
            "final_response":      output.final_response,
            "summarization_done":  True,
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  NORMAL FLOW SUMMARY  (LLM + template fallback)
    # ══════════════════════════════════════════════════════════════════════════

    async def _build_normal_summary(
        self,
        provisional_diagnosis:  str,
        differential_diagnoses: list[str],
        patient_explanation:    str,
        clinician_summary:      str,
        recommended_tests:      list[str],
        next_steps:             list[str],
        prescription_medicines: list[dict],
        blocked_medicines:      list[str],
        symptoms:               list[str],
        severity:               str,
        onset:                  str,
        allergy_warnings:       list[str],
        chronic_conditions:     list[str],
        icd_code:               Optional[str],
        groq_confidence:        float,
        cohere_confidence:      float,
        final_confidence:       float,
        confidence_agreement:   bool,
        guardrails_passed:      bool,
        patient_memory_block:   str,
        diagnosis_reasoning:    str,
        session_id:             str,
    ) -> SummaryOutput:
        """Generate a full normal-flow summary using Groq + template."""

        # Active (unblocked) medicines
        active_meds = [
            m for m in prescription_medicines
            if not m.get("blocked")
        ]

        # ── Build patient summary via LLM ─────────────────────────────────────
        patient_summary = ""
        try:
            patient_summary = await self._llm_patient_summary(
                provisional_diagnosis  = provisional_diagnosis,
                patient_explanation    = patient_explanation,
                active_meds            = active_meds,
                recommended_tests      = recommended_tests,
                next_steps             = next_steps,
                symptoms               = symptoms,
                severity               = severity,
                onset                  = onset,
                final_confidence       = final_confidence,
                allergy_warnings       = allergy_warnings,
                diagnosis_reasoning    = diagnosis_reasoning,
            )
        except Exception as exc:
            log.warning("LLM patient summary failed, using template: %s", exc)

        if not patient_summary:
            patient_summary = self._template_patient_summary(
                provisional_diagnosis = provisional_diagnosis,
                patient_explanation   = patient_explanation,
                active_meds           = active_meds,
                recommended_tests     = recommended_tests,
                next_steps            = next_steps,
                final_confidence      = final_confidence,
            )

        # ── Build clinician note via LLM ──────────────────────────────────────
        clinician_note = ""
        try:
            clinician_note = await self._llm_clinician_note(
                provisional_diagnosis  = provisional_diagnosis,
                differential_diagnoses = differential_diagnoses,
                symptoms               = symptoms,
                severity               = severity,
                onset                  = onset,
                active_meds            = active_meds,
                blocked_medicines      = blocked_medicines,
                recommended_tests      = recommended_tests,
                allergy_warnings       = allergy_warnings,
                chronic_conditions     = chronic_conditions,
                icd_code               = icd_code,
                groq_confidence        = groq_confidence,
                cohere_confidence      = cohere_confidence,
                final_confidence       = final_confidence,
                confidence_agreement   = confidence_agreement,
                guardrails_passed      = guardrails_passed,
                diagnosis_reasoning    = diagnosis_reasoning,
            )
        except Exception as exc:
            log.warning("LLM clinician note failed, using template: %s", exc)

        if not clinician_note:
            clinician_note = self._template_clinician_note(
                provisional_diagnosis  = provisional_diagnosis,
                differential_diagnoses = differential_diagnoses,
                symptoms               = symptoms,
                severity               = severity,
                groq_confidence        = groq_confidence,
                cohere_confidence      = cohere_confidence,
                final_confidence       = final_confidence,
                icd_code               = icd_code,
                active_meds            = active_meds,
                recommended_tests      = recommended_tests,
                allergy_warnings       = allergy_warnings,
                guardrails_passed      = guardrails_passed,
            )

        # ── Build session summary (for DB storage) ────────────────────────────
        session_summary = self._build_session_summary(
            provisional_diagnosis  = provisional_diagnosis,
            symptoms               = symptoms,
            severity               = severity,
            final_confidence       = final_confidence,
            routing_decision       = "normal_flow",
            active_meds            = active_meds,
            icd_code               = icd_code,
        )

        return SummaryOutput(
            patient_summary = patient_summary,
            clinician_note  = clinician_note,
            session_summary = session_summary,
            final_response  = patient_summary,
        )

    # ── LLM Patient Summary ───────────────────────────────────────────────────

    async def _llm_patient_summary(
        self,
        provisional_diagnosis: str,
        patient_explanation:   str,
        active_meds:           list[dict],
        recommended_tests:     list[str],
        next_steps:            list[str],
        symptoms:              list[str],
        severity:              str,
        onset:                 str,
        final_confidence:      float,
        allergy_warnings:      list[str],
        diagnosis_reasoning:   str = "",
    ) -> str:
        groq = self._get_groq()
        if not groq:
            return ""

        meds_str = "\n".join([
            f"- {m.get('generic_name') or m.get('name')} {m.get('dosage', '')} "
            f"— {m.get('frequency', '')} ({m.get('route', 'Oral')})"
            for m in active_meds
        ]) or "No specific medicines prescribed for this assessment."

        tests_str = "\n".join(f"- {t}" for t in recommended_tests) or "None required at this stage."
        steps_str = "\n".join(f"- {s}" for s in next_steps) or "Follow general care instructions."
        allergy_str = "; ".join(allergy_warnings) if allergy_warnings else "None"

        # Use patient_explanation if available; fall back to diagnosis_reasoning so the
        # LLM always has substantive content to summarise — prevents boilerplate output.
        explanation_block = (
            patient_explanation[:600]
            if patient_explanation
            else (diagnosis_reasoning[:600] if diagnosis_reasoning else "")
        )
        explanation_note = (
            ""
            if patient_explanation
            else (
                "\nNOTE: No pre-written patient explanation available. "
                "Base your summary on the DIAGNOSIS, SYMPTOMS, and CLINICAL REASONING above.\n"
                if explanation_block
                else
                "\nNOTE: Write the explanation directly from the DIAGNOSIS and SYMPTOMS.\n"
            )
        )

        user_message = (
            f"Write a patient-friendly summary for this health assessment:\n\n"
            f"DIAGNOSIS: {provisional_diagnosis}\n"
            f"AI EXPLANATION: {explanation_block}\n"
            f"{explanation_note}\n"
            f"SYMPTOMS: {', '.join(symptoms) if symptoms else 'Not specified'}\n"
            f"SEVERITY: {severity.upper()}\n"
            f"ONSET: {onset or 'Not specified'}\n"
            f"AI CONFIDENCE: {final_confidence:.1f}%\n\n"
            f"PRESCRIBED MEDICINES:\n{meds_str}\n\n"
            f"RECOMMENDED TESTS:\n{tests_str}\n\n"
            f"NEXT STEPS:\n{steps_str}\n\n"
            f"KNOWN ALLERGIES: {allergy_str}\n\n"
            "Write a warm, clear patient summary using the above information. "
            "Be specific to the diagnosis and symptoms — do NOT use generic placeholder text."
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _PATIENT_SUMMARY_SYSTEM},
                    {"role": "user",   "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content.strip()

        return await asyncio.to_thread(_call)

    # ── LLM Clinician Note ────────────────────────────────────────────────────

    async def _llm_clinician_note(
        self,
        provisional_diagnosis:  str,
        differential_diagnoses: list[str],
        symptoms:               list[str],
        severity:               str,
        onset:                  str,
        active_meds:            list[dict],
        blocked_medicines:      list[str],
        recommended_tests:      list[str],
        allergy_warnings:       list[str],
        chronic_conditions:     list[str],
        icd_code:               Optional[str],
        groq_confidence:        float,
        cohere_confidence:      float,
        final_confidence:       float,
        confidence_agreement:   bool,
        guardrails_passed:      bool,
        diagnosis_reasoning:    str,
    ) -> str:
        groq = self._get_groq()
        if not groq:
            return ""

        meds_str = ", ".join([
            f"{m.get('generic_name') or m.get('name')} {m.get('dosage', '')}".strip()
            for m in active_meds
        ]) or "None"

        user_message = (
            f"Write a structured clinical note for this AI-assisted assessment:\n\n"
            f"Provisional Diagnosis: {provisional_diagnosis}"
            + (f" [ICD-10: {icd_code}]" if icd_code else "") + "\n"
            f"Differentials: {', '.join(differential_diagnoses) or 'None'}\n"
            f"Symptoms: {', '.join(symptoms)}\n"
            f"Severity: {severity.upper()} | Onset: {onset or 'N/A'}\n"
            f"Chronic Conditions: {', '.join(chronic_conditions) or 'None'}\n"
            f"Allergies: {'; '.join(allergy_warnings) or 'None'}\n\n"
            f"AI Reasoning (excerpt): {diagnosis_reasoning[:400]}\n\n"
            f"Prescribed: {meds_str}\n"
            f"Blocked Medicines: {', '.join(blocked_medicines) or 'None'}\n"
            f"Investigations: {', '.join(recommended_tests) or 'None'}\n\n"
            f"Groq Confidence: {groq_confidence:.1f}% | "
            f"Cohere Confidence: {cohere_confidence:.1f}% | "
            f"Final: {final_confidence:.1f}% | "
            f"Agreement: {'Yes' if confidence_agreement else 'No'}\n"
            f"Guardrails Passed: {'Yes' if guardrails_passed else 'No'}\n\n"
            "Write the clinical note using the format specified."
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _CLINICIAN_SUMMARY_SYSTEM},
                    {"role": "user",   "content": user_message},
                ],
                temperature=0.1,
                max_tokens=800,
            )
            return resp.choices[0].message.content.strip()

        return await asyncio.to_thread(_call)

    # ══════════════════════════════════════════════════════════════════════════
    #  TEMPLATE FALLBACKS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _template_patient_summary(
        provisional_diagnosis: str,
        patient_explanation:   str,
        active_meds:           list[dict],
        recommended_tests:     list[str],
        next_steps:            list[str],
        final_confidence:      float,
    ) -> str:
        """Structured template used when the LLM is unavailable."""
        lines = ["## Your Health Assessment\n"]

        if patient_explanation:
            lines.append(patient_explanation)
        elif provisional_diagnosis:
            lines.append(
                f"Based on your symptoms, our AI system has identified a possible "
                f"**{provisional_diagnosis}** as the most likely condition "
                f"(confidence: {final_confidence:.0f}%). "
                f"Please consult a licensed doctor to confirm this assessment."
            )

        if active_meds:
            lines.append("\n### Recommended Medicines")
            for med in active_meds:
                name   = med.get("generic_name") or med.get("name") or "Unknown"
                dosage = med.get("dosage", "")
                freq   = med.get("frequency", "")
                route  = med.get("route", "Oral")
                lines.append(f"• **{name}** {dosage} — {freq} ({route})")

        if recommended_tests:
            lines.append("\n### Recommended Tests")
            for test in recommended_tests:
                lines.append(f"• {test}")

        if next_steps:
            lines.append("\n### Next Steps")
            for i, step in enumerate(next_steps, 1):
                lines.append(f"{i}. {step}")

        lines.append(
            "\n---\n"
            "_This assessment was generated by an AI clinical decision support system. "
            "Always consult a licensed healthcare provider before starting any treatment._"
        )

        return "\n".join(lines)

    @staticmethod
    def _template_clinician_note(
        provisional_diagnosis:  str,
        differential_diagnoses: list[str],
        symptoms:               list[str],
        severity:               str,
        groq_confidence:        float,
        cohere_confidence:      float,
        final_confidence:       float,
        icd_code:               Optional[str],
        active_meds:            list[dict],
        recommended_tests:      list[str],
        allergy_warnings:       list[str],
        guardrails_passed:      bool,
    ) -> str:
        meds_str = ", ".join([
            f"{m.get('generic_name') or m.get('name')} {m.get('dosage', '')}".strip()
            for m in active_meds
        ]) or "None"

        return (
            f"CC: {', '.join(symptoms) or 'Not specified'}\n"
            f"HPI: Patient presents with {', '.join(symptoms)} of {severity} severity.\n"
            f"ASSESSMENT: {provisional_diagnosis}"
            + (f" [ICD-10: {icd_code}]" if icd_code else "") + "\n"
            f"DIFFERENTIALS: {', '.join(differential_diagnoses) or 'None'}\n"
            f"PLAN: Investigations — {', '.join(recommended_tests) or 'None'}. "
            f"Treatment — {meds_str}.\n"
            f"KNOWN ALLERGIES: {'; '.join(allergy_warnings) or 'None'}\n"
            f"AI CONFIDENCE: Groq={groq_confidence:.1f}% | Cohere={cohere_confidence:.1f}% | "
            f"Final={final_confidence:.1f}%\n"
            f"SAFETY FLAGS: Guardrails {'PASSED' if guardrails_passed else 'FAILED'}\n"
            f"DISPOSITION: Normal flow — prescription issued by AI with guardrails."
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  EMERGENCY & DOCTOR REVIEW SUMMARIES
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_emergency_summary(
        emergency_patient_message: str,
        emergency_actions:         list[str],
        emergency_helplines:       list[str],
        symptoms:                  list[str],
        provisional_diagnosis:     str,
        session_id:                str,
    ) -> SummaryOutput:
        """Build summary for emergency routing."""
        patient_summary = emergency_patient_message or (
            "⚠️ Your symptoms indicate a potential medical emergency. "
            "Please call emergency services (112 / 108) immediately. "
            "Do not drive yourself — wait for emergency services."
        )

        if emergency_actions:
            actions_str = "\n".join(f"{i}. {a}" for i, a in enumerate(emergency_actions, 1))
            patient_summary += f"\n\n**Immediate Actions:**\n{actions_str}"

        if emergency_helplines:
            helplines_str = "\n".join(emergency_helplines)
            patient_summary += f"\n\n**Emergency Helplines:**\n{helplines_str}"

        clinician_note = (
            f"CC: Emergency presentation — {', '.join(symptoms) or 'critical symptoms'}\n"
            f"ASSESSMENT: EMERGENCY — {provisional_diagnosis or 'Immediate medical attention required'}\n"
            f"DISPOSITION: Routed to emergency protocol. Patient advised to seek immediate care.\n"
            f"SESSION: {session_id}"
        )

        session_summary = (
            f"EMERGENCY SESSION [{session_id}]: Patient presented with "
            f"{', '.join(symptoms) or 'critical symptoms'}. "
            f"Emergency routing triggered. Patient directed to emergency services."
        )

        return SummaryOutput(
            patient_summary = patient_summary,
            clinician_note  = clinician_note,
            session_summary = session_summary,
            final_response  = patient_summary,
        )

    @staticmethod
    def _build_doctor_review_summary(
        patient_waiting_message: str,
        provisional_diagnosis:   str,
        doctor_review_priority:  str,
        symptoms:                list[str],
        final_confidence:        float,
        session_id:              str,
    ) -> SummaryOutput:
        """Build summary for doctor review routing."""
        patient_summary = patient_waiting_message or (
            f"Based on your symptoms, our AI has identified a possible "
            f"**{provisional_diagnosis or 'condition'}** "
            f"(confidence: {final_confidence:.0f}%). "
            "However, your case has been flagged for doctor review to ensure "
            "the highest accuracy and safety.\n\n"
            "🩺 A doctor will review your case shortly. "
            "You will be notified once the review is complete.\n\n"
            "In the meantime:\n"
            "• If symptoms worsen suddenly, call 112 immediately\n"
            "• Do not self-medicate\n"
            "• Rest and stay hydrated"
        )

        priority_label = doctor_review_priority.upper() if doctor_review_priority else "ROUTINE"

        clinician_note = (
            f"CC: {', '.join(symptoms) or 'Symptoms reported'}\n"
            f"ASSESSMENT: {provisional_diagnosis or 'Undetermined'} "
            f"(AI Confidence: {final_confidence:.1f}%)\n"
            f"DISPOSITION: Doctor review required — Priority: {priority_label}\n"
            f"STATUS: Workflow paused pending human verification.\n"
            f"SESSION: {session_id}"
        )

        session_summary = (
            f"DOCTOR REVIEW [{session_id}]: Patient presented with "
            f"{', '.join(symptoms[:3]) or 'reported symptoms'}. "
            f"Provisional diagnosis: {provisional_diagnosis or 'Undetermined'} "
            f"(confidence: {final_confidence:.1f}%). "
            f"Flagged for {priority_label} doctor review."
        )

        return SummaryOutput(
            patient_summary = patient_summary,
            clinician_note  = clinician_note,
            session_summary = session_summary,
            final_response  = patient_summary,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  SESSION SUMMARY BUILDER
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_session_summary(
        provisional_diagnosis: str,
        symptoms:              list[str],
        severity:              str,
        final_confidence:      float,
        routing_decision:      str,
        active_meds:           list[dict],
        icd_code:              Optional[str],
    ) -> str:
        """One-paragraph session summary stored in the DB ChatSession.summary column."""
        meds = ", ".join([
            (m.get("generic_name") or m.get("name") or "Unknown")
            for m in active_meds[:4]
        ])

        icd_str = f" (ICD-10: {icd_code})" if icd_code else ""
        meds_str = f" Prescribed: {meds}." if meds else ""
        routing_str = routing_decision.replace("_", " ").title()

        return (
            f"Patient presented with {', '.join(symptoms[:4]) or 'reported symptoms'} "
            f"of {severity} severity. "
            f"AI provisional diagnosis: {provisional_diagnosis or 'Undetermined'}{icd_str} "
            f"(confidence: {final_confidence:.1f}%).{meds_str} "
            f"Workflow outcome: {routing_str}."
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  PERSISTENCE HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    async def _persist_summary(
        self,
        session_db_id:    Optional[int],
        session_id:       str,
        summary:          str,
        groq_confidence:  float,
        cohere_confidence: float,
        final_confidence: float,
    ) -> None:
        """Persist the session summary and confidence scores to SQLite."""
        if not session_db_id and session_id:
            session_db_id = await self._resolve_session_db_id(session_id)

        if not session_db_id:
            return

        try:
            from backend.database.db_manager import db  # noqa
            await db.complete_session(
                session_db_id     = session_db_id,
                summary           = summary,
                groq_confidence   = groq_confidence,
                cohere_confidence = cohere_confidence,
                final_confidence  = final_confidence,
            )
            log.debug("Session summary persisted for db_id=%s", session_db_id)
        except Exception as exc:
            log.warning("Failed to persist session summary: %s", exc)

    @staticmethod
    async def _resolve_session_db_id(session_id: str) -> Optional[int]:
        try:
            from backend.database.db_manager import db  # noqa
            session = await db.get_session_by_session_id(session_id)
            return session.id if session else None
        except Exception:
            return None

    async def _store_in_semantic_memory(
        self,
        patient_id:    str,
        session_id:    str,
        diagnosis:     str,
        symptoms:      list[str],
        confidence:    float,
        routing:       str,
    ) -> None:
        """Embed the final diagnosis in ChromaDB for future retrieval."""
        try:
            from backend.memory.semantic_memory import semantic_mem  # noqa
            await semantic_mem.store_diagnosis(
                patient_id        = patient_id,
                session_id        = session_id,
                diagnosis         = diagnosis,
                symptoms          = symptoms,
                confidence        = confidence,
                routing_decision  = routing,
            )
        except Exception as exc:
            log.warning("Failed to store diagnosis in semantic memory: %s", exc)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = SummarizationAgent()


async def summarization_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Summarization Agent.

    Reads from state  : see module docstring for full list
    Writes to state   : see module docstring for full list
    """
    # ── Insurance workflow short-circuit ──────────────────────────────────────
    # The summarization_agent is shared by both the medical chat workflow and
    # the insurance claim workflow. When called from the insurance workflow,
    # state["workflow_type"] == "insurance_claim" and the relevant keys are
    # claim-specific (routing_decision, fraud_risk, net_payable, etc.).
    # Running the medical diagnosis summarization path produces nonsense output.
    # Instead, build a clean insurance-specific summary and return early.
    if state.get("workflow_type") == "insurance_claim":
        routing        = state.get("routing_decision", "")
        fraud_risk     = state.get("fraud_risk", "Low")
        fraud_score    = state.get("fraud_score", 0.0)
        fraud_flags    = state.get("fraud_flags", [])
        fraud_reasoning = state.get("fraud_reasoning", "")
        relevancy      = state.get("final_relevancy", 0.0)
        groq_rel       = state.get("groq_relevancy", 0.0)
        cohere_rel     = state.get("cohere_relevancy", 0.0)
        rel_agreement  = state.get("relevancy_agreement", False)
        amount         = state.get("net_payable") or state.get("amount", 0.0)
        coverage_amt   = state.get("coverage_amount", 0.0)
        deductible     = state.get("deductible_applied", 0.0)
        claim_type     = state.get("claim_type", "claim")
        claim_id       = state.get("claim_id", "N/A")
        hospital       = state.get("hospital_name") or state.get("parsed_hospital", "")
        val_notes      = state.get("validation_notes", [])
        val_warnings   = state.get("validation_warnings", [])
        exclusions     = state.get("exclusions_found", [])
        matched_clauses = state.get("matched_clauses", [])
        rejection_reason = state.get("rejection_reason", "")
        review_reason  = state.get("review_reason", "")

        # ── Build relevancy bar (same style as medical confidence bar) ─────────
        rel_pct     = min(100, max(0, int(relevancy)))
        filled      = round(rel_pct / 20)           # 0–5 blocks
        empty       = 5 - filled
        bar         = "🟩" * filled + "⬜" * empty
        agree_icon  = "✔ Models agree" if rel_agreement else "⚠ Models differ"
        score_line  = (
            f"{bar} {rel_pct}% relevancy  "
            f"Groq: {groq_rel:.0f}% | Cohere: {cohere_rel:.0f}% | {agree_icon}"
        )

        # ── Fraud flags block ────────────────────────────────────────────────────
        fraud_block = ""
        if fraud_flags:
            items = "\n".join(f"  • {f}" for f in fraud_flags)
            fraud_block = f"\nFlags Detected\n{items}\n"

        # ── Exclusions / policy notes block ───────────────────────────────
        exclusion_block = ""
        if exclusions:
            items = "\n".join(f"  • {e}" for e in exclusions[:5])
            exclusion_block = f"\nPolicy Exclusions Applied\n{items}\n"

        # ── Matched policy clauses ────────────────────────────────────────
        clauses_block = ""
        if matched_clauses:
            items = "\n".join(f"  • {c}" for c in matched_clauses[:3])
            clauses_block = f"\nMatched Policy Clauses\n{items}\n"

        # ── Financials block ──────────────────────────────────────────────
        financial_block = ""
        if coverage_amt or deductible:
            financial_block = (
                f"\nClaim Breakdown\n"
                f"  Coverage amount  : ₹{coverage_amt:,.2f}\n"
                f"  Deductible       : ₹{deductible:,.2f}\n"
                f"  Net payable      : ₹{amount:,.2f}\n"
            )
        elif amount:
            financial_block = f"\nClaimed Amount: ₹{amount:,.2f}\n"

        # ── Compose outcome-specific body ────────────────────────────────
        if fraud_risk in ("High", "Very High"):
            headline = f"⚠️ Claim Flagged for Fraud Review"
            reason_text = fraud_reasoning or f"Fraud risk assessed as {fraud_risk}."
            if fraud_flags:
                reason_text += f" Specific flags: {'; '.join(fraud_flags[:3])}."
            outcome_body = (
                f"Your {claim_type} claim has been escalated to our fraud review team "
                f"due to anomalies detected during automated screening.\n\n"
                f"Reason for Flagging\n"
                f"{reason_text}\n"
                f"{fraud_block}"
                f"\nWhat Happens Next\n"
                f"  1. A fraud analyst will review your claim within 48 hours.\n"
                f"  2. You may be contacted for supporting documents.\n"
                f"  3. If cleared, the claim will be processed normally.\n"
                f"  4. You will receive a written outcome by email.\n"
            )
            claim_status = "fraud_flagged"

        elif routing == "auto_approve":
            headline = f"✅ Claim Approved"
            outcome_body = (
                f"We are pleased to confirm that your {claim_type} claim "
                f"has been approved and will be processed for reimbursement.\n"
                f"{financial_block}"
                f"{clauses_block}"
                f"\nWhat Happens Next\n"
                f"  1. Reimbursement will be credited within 5–7 working days.\n"
                f"  2. You will receive a confirmation email with transaction details.\n"
                f"  3. For queries, quote your Claim Reference below.\n"
            )
            claim_status = "approved"

        elif routing == "reject":
            reason = rejection_reason or (val_notes[0] if val_notes else "claim does not meet policy criteria")
            headline = f"❌ Claim Rejected"
            outcome_body = (
                f"After reviewing your {claim_type} claim, we are unable to process "
                f"it at this time.\n\n"
                f"Reason for Rejection\n"
                f"{reason}\n"
                f"{exclusion_block}"
                f"\nWhat You Can Do\n"
                f"  1. Review the rejection reason and your policy document carefully.\n"
                f"  2. If you believe this is incorrect, you can appeal within 30 days.\n"
                f"  3. Contact our grievance team with your Claim Reference to initiate an appeal.\n"
                f"  4. Provide additional supporting documents if applicable.\n"
            )
            claim_status = "rejected"

        elif routing == "manual_review":
            reason = review_reason or (val_warnings[0] if val_warnings else "additional verification required")
            headline = f"🔍 Claim Under Manual Review"
            outcome_body = (
                f"Your {claim_type} claim requires additional review by a claims officer "
                f"before a decision can be made.\n\n"
                f"Reason for Manual Review\n"
                f"{reason}\n"
                f"{financial_block}"
                f"\nWhat Happens Next\n"
                f"  1. A claims officer will assess your case within 2–3 working days.\n"
                f"  2. You may be contacted for clarification or additional documents.\n"
                f"  3. You will receive the decision by email once review is complete.\n"
                f"  4. Track your claim status using the reference below.\n"
            )
            claim_status = "pending_manual"

        else:
            headline = f"Your Claim is Being Processed"
            outcome_body = (
                f"Your {claim_type} claim has been received and is currently being evaluated.\n"
                f"{financial_block}"
                f"\nWhat Happens Next\n"
                f"  1. Our system is completing the automated review.\n"
                f"  2. You will be notified once a decision is reached.\n"
            )
            claim_status = "processing"

        # ── Hospital line ──────────────────────────────────────────────────────────
        hospital_line = f"  Hospital / Provider : {hospital}\n" if hospital else ""

        # ── Assemble full structured patient summary ───────────────────────────
        patient_summary = (
            f"Your Insurance Claim Summary\n\n"
            f"{headline}\n\n"
            f"{outcome_body}\n"
            f"Claim Details\n"
            f"  Claim Reference : {claim_id}\n"
            f"  Claim Type      : {claim_type}\n"
            f"{hospital_line}"
            f"  Fraud Risk      : {fraud_risk}\n\n"
            f"{score_line}\n\n"
            f"Not satisfied? You can request a manual review below."
        )

        session_summary = (
            f"Insurance claim | type={claim_type} | amount={amount:.2f} | "
            f"routing={routing} | fraud={fraud_risk} | relevancy={relevancy:.1f}%"
        )
        return {
            "summary":            session_summary,
            "patient_summary":    patient_summary,
            "final_response":     patient_summary,
            "claim_status":       claim_status,
            "summarization_done": True,
        }
    result = await _agent.run(
        provisional_diagnosis     = state.get("provisional_diagnosis", ""),
        differential_diagnoses    = state.get("differential_diagnoses", []),
        diagnosis_reasoning       = state.get("diagnosis_reasoning", ""),
        patient_explanation       = state.get("patient_explanation", ""),
        clinician_summary         = state.get("clinician_summary", ""),
        recommended_tests         = state.get("recommended_tests", []),
        next_steps                = state.get("next_steps", []),
        prescription_medicines    = state.get("prescription_medicines", []),
        blocked_medicines         = state.get("blocked_medicines", []),
        groq_confidence           = state.get("groq_confidence", 0.0),
        cohere_confidence         = state.get("cohere_confidence", 0.0),
        final_confidence          = state.get("final_confidence", 0.0),
        confidence_agreement      = state.get("confidence_agreement", False),
        routing_decision          = state.get("routing_decision", "normal_flow"),
        emergency_detected        = state.get("emergency_detected", False),
        symptoms                  = state.get("symptoms", []),
        severity                  = state.get("severity", "mild"),
        onset                     = state.get("onset", ""),
        allergy_warnings          = state.get("allergy_warnings", []),
        chronic_conditions        = state.get("chronic_conditions", []),
        icd_code                  = state.get("icd_code"),
        standard_treatments       = state.get("standard_treatments", []),
        interaction_report        = state.get("interaction_report", ""),
        guardrails_report         = state.get("guardrails_report", ""),
        guardrails_passed         = state.get("guardrails_passed", True),
        emergency_patient_message = state.get("emergency_patient_message", ""),
        emergency_actions         = state.get("emergency_actions", []),
        emergency_helplines       = state.get("emergency_helplines", []),
        patient_waiting_message   = state.get("patient_waiting_message", ""),
        doctor_review_priority    = state.get("doctor_review_priority", ""),
        patient_memory_block      = state.get("patient_memory_block", ""),
        patient_context           = state.get("patient_context", {}),
        existing_final_response   = state.get("final_response", ""),
        session_id                = state.get("session_id", ""),
        patient_id                = state.get("patient_id", ""),
        session_db_id             = state.get("session_db_id"),
        trace_id                  = state.get("trace_id"),
        # FIX: pass document context so summarization can incorporate findings
        extracted_text            = state.get("extracted_text", ""),
        doc_summary               = state.get("doc_summary", ""),
        doc_type                  = state.get("doc_type", ""),
        extracted_entities        = state.get("extracted_entities", {}),
        workflow_type             = state.get("workflow_type", "medical_general"),
    )
    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.summarization_agent"""
    agent = SummarizationAgent()

    cases = [
        {
            "label": "Normal flow — Viral Fever",
            "provisional_diagnosis": "Viral Fever",
            "differential_diagnoses": ["Dengue Fever", "Malaria"],
            "patient_explanation": (
                "Based on your symptoms, our assessment suggests you may have a viral fever. "
                "This is a common self-limiting illness. Rest and hydration are the main treatments."
            ),
            "symptoms": ["fever", "chills", "body ache", "headache"],
            "severity": "moderate",
            "onset": "3 days ago",
            "recommended_tests": ["CBC", "Dengue NS1 Antigen"],
            "next_steps": ["Rest at home", "Stay hydrated", "Monitor temperature"],
            "prescription_medicines": [
                {"generic_name": "Paracetamol", "dosage": "500mg", "frequency": "Every 6 hours", "route": "Oral", "blocked": False},
                {"generic_name": "Cetirizine", "dosage": "10mg", "frequency": "Once daily", "route": "Oral", "blocked": False},
            ],
            "groq_confidence": 85.0,
            "cohere_confidence": 88.0,
            "final_confidence": 86.6,
            "confidence_agreement": True,
            "routing_decision": "normal_flow",
            "guardrails_passed": True,
            "icd_code": "B34.9",
            "session_id": "CH_1091",
            "patient_id": "PAT_00291",
        },
        {
            "label": "Emergency routing",
            "provisional_diagnosis": "EMERGENCY — Possible Cardiac Event",
            "emergency_patient_message": (
                "⚠️ Your symptoms indicate a possible HEART ATTACK. "
                "Call 112 or 108 IMMEDIATELY. Do not drive yourself."
            ),
            "emergency_actions": [
                "Call 112 for an ambulance immediately",
                "Sit or lie down — do not exert yourself",
                "Chew one aspirin (325mg) if available and not allergic",
            ],
            "emergency_helplines": ["🚨 Emergency: 112", "🏥 Ambulance: 108"],
            "symptoms": ["chest pain", "sweating", "left arm pain"],
            "severity": "critical",
            "routing_decision": "emergency",
            "emergency_detected": True,
            "session_id": "CH_1092",
            "patient_id": "PAT_00291",
        },
        {
            "label": "Doctor review routing",
            "provisional_diagnosis": "Typhoid Fever",
            "patient_waiting_message": (
                "Based on your symptoms, our AI has identified a possible Typhoid Fever. "
                "However, your case has been flagged for doctor verification. "
                "A doctor will review your case shortly."
            ),
            "symptoms": ["fever", "headache", "abdominal pain"],
            "severity": "moderate",
            "final_confidence": 65.9,
            "routing_decision": "doctor_review",
            "doctor_review_priority": "urgent",
            "session_id": "CH_1093",
            "patient_id": "PAT_00291",
        },
    ]

    for case in cases:
        label = case.pop("label")
        result = await agent.run(**case)
        print(f"\n{'='*60}")
        print(f"Case: {label}")
        print(f"Summary ({len(result['summary'])} chars): {result['summary'][:150]}...")
        print(f"\nPatient Summary Preview:\n{result['patient_summary'][:300]}")
        print(f"\nClinician Note Preview:\n{result['clinician_note'][:300]}")


if __name__ == "__main__":
    asyncio.run(_demo())
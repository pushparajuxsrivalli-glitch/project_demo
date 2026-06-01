"""
MediGraph AI — Human Verification Agent
=========================================
Human-in-the-loop node that handles the "doctor_review" routing branch.
Triggered when:
  - routing_decision == "doctor_review"
  - final_confidence < 80%
  - |groq_confidence - cohere_confidence| > 15%  (LLM divergence)
  - has_chronic_condition == True with ambiguous diagnosis
  - allergy_warnings are present

Responsibilities
----------------
- Compile a complete Doctor Review Package from all upstream agent outputs:
    * patient demographics + vitals + history summary
    * extracted symptoms, severity, onset
    * provisional diagnosis + differential diagnoses
    * Groq confidence, Cohere confidence, final confidence
    * clinical reasoning chain
    * recommended tests
    * next steps
    * allergy warnings
    * active medications
    * workflow trace summary
- Persist a DoctorApproval record in SQLite via db_manager
- Pause the LangGraph workflow (return a "waiting" state)
- Generate a structured patient-facing "under review" message
- Generate a structured doctor-facing review brief (for the approval panel)
- Provide a resume token so the workflow can continue after approval
- Update session and trace status to "pending_doctor"

Design
------
- Does NOT call any LLM — this is a pure data assembly + DB write node.
- The "pause" is implemented by writing routing_decision = "doctor_review"
  and human_review_pending = True into state.
- The actual resume is triggered externally by the Doctor Approval API
  endpoint (POST /api/trace/approve/{session_id}) which updates the DB
  and re-triggers the workflow continuation via a separate resume node.
- All compiled data is stored in state["doctor_review_package"] so the
  frontend approval panel can display it without another DB query.

Doctor Review Package structure
--------------------------------
  patient_summary    : str   — demographics + vitals block
  clinical_summary   : str   — symptoms + diagnosis + reasoning
  confidence_summary : str   — Groq / Cohere / final scores
  allergy_warnings   : list  — any drug/allergy conflicts
  recommended_tests  : list  — tests suggested by Diagnosis Agent
  next_steps         : list  — suggested next steps
  trace_summary      : str   — human-readable workflow trace
  review_reason      : str   — why this case was flagged for review
  priority           : str   — routine | urgent | critical

LangGraph integration
---------------------
Reads from state:
    state["provisional_diagnosis"]    : str
    state["differential_diagnoses"]   : list[str]
    state["diagnosis_reasoning"]      : str
    state["clinician_summary"]        : str
    state["patient_explanation"]      : str
    state["recommended_tests"]        : list[str]
    state["next_steps"]               : list[str]
    state["groq_confidence"]          : float
    state["cohere_confidence"]        : float
    state["final_confidence"]         : float
    state["confidence_delta"]         : float
    state["confidence_agreement"]     : bool
    state["confidence_prompt_block"]  : str
    state["symptoms"]                 : list[str]
    state["severity"]                 : str
    state["onset"]                    : str
    state["red_flags"]                : list[str]
    state["allergy_warnings"]         : list[str]
    state["active_medications"]       : list[dict]
    state["chronic_conditions"]       : list[str]
    state["has_chronic_condition"]    : bool
    state["patient_memory_block"]     : str
    state["history_summary"]          : str
    state["routing_decision"]         : str
    state["emergency_detected"]       : bool
    state["session_id"]               : str
    state["patient_id"]               : str
    state["trace_id"]                 : str | None

Writes to state:
    state["human_review_pending"]      : bool
    state["doctor_review_package"]     : dict
    state["doctor_review_reason"]      : str
    state["doctor_review_priority"]    : str
    state["doctor_approval_id"]        : int | None
    state["patient_waiting_message"]   : str
    state["final_response"]            : str
    state["routing_decision"]          : str  (stays "doctor_review")
    state["human_verification_done"]   : bool

Usage (standalone)
------------------
    from backend.agents.human_verification_agent import HumanVerificationAgent

    agent = HumanVerificationAgent()
    result = await agent.run(
        provisional_diagnosis="Typhoid Fever",
        groq_confidence=72.0,
        cohere_confidence=58.0,
        final_confidence=65.9,
        symptoms=["fever", "headache", "abdominal pain"],
        session_id="CH_1091",
        session_db_id=5,
        trace_id="TRC-MED-1091-A3F2C8D1",
    )
    print(result["doctor_review_priority"])
    print(result["patient_waiting_message"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.human_verification_agent import human_verification_node

    graph.add_node("human_verification", human_verification_node)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

log = logging.getLogger("medigraph.human_verification_agent")

# ── Priority thresholds ───────────────────────────────────────────────────────
CRITICAL_CONFIDENCE_THRESHOLD = 50.0   # below this → critical priority
URGENT_CONFIDENCE_THRESHOLD   = 65.0   # below this → urgent priority
# above 65% with doctor_review flag → routine priority


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DoctorReviewPackage:
    """
    Complete review package compiled for the doctor approval panel.
    Stored in state["doctor_review_package"] and persisted to SQLite.
    """
    # Review metadata
    review_reason:     str   = ""
    priority:          str   = "routine"   # routine | urgent | critical
    flagged_at:        str   = ""

    # Patient context
    patient_summary:   str   = ""

    # Clinical findings
    clinical_summary:  str   = ""

    # Confidence scoring
    confidence_summary: str  = ""

    # Structured fields for the approval panel UI
    provisional_diagnosis:   str       = ""
    differential_diagnoses:  list[str] = field(default_factory=list)
    symptoms:                list[str] = field(default_factory=list)
    severity:                str       = ""
    onset:                   str       = ""
    red_flags:               list[str] = field(default_factory=list)
    allergy_warnings:        list[str] = field(default_factory=list)
    active_medications:      list[str] = field(default_factory=list)
    chronic_conditions:      list[str] = field(default_factory=list)
    recommended_tests:       list[str] = field(default_factory=list)
    next_steps:              list[str] = field(default_factory=list)

    # Confidence scores
    groq_confidence:    float = 0.0
    cohere_confidence:  float = 0.0
    final_confidence:   float = 0.0
    confidence_delta:   float = 0.0

    # Trace
    trace_summary:      str   = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_reason":           self.review_reason,
            "priority":                self.priority,
            "flagged_at":              self.flagged_at,
            "patient_summary":         self.patient_summary,
            "clinical_summary":        self.clinical_summary,
            "confidence_summary":      self.confidence_summary,
            "provisional_diagnosis":   self.provisional_diagnosis,
            "differential_diagnoses":  self.differential_diagnoses,
            "symptoms":                self.symptoms,
            "severity":                self.severity,
            "onset":                   self.onset,
            "red_flags":               self.red_flags,
            "allergy_warnings":        self.allergy_warnings,
            "active_medications":      self.active_medications,
            "chronic_conditions":      self.chronic_conditions,
            "recommended_tests":       self.recommended_tests,
            "next_steps":              self.next_steps,
            "groq_confidence":         self.groq_confidence,
            "cohere_confidence":       self.cohere_confidence,
            "final_confidence":        self.final_confidence,
            "confidence_delta":        self.confidence_delta,
            "trace_summary":           self.trace_summary,
        }

    def to_doctor_brief(self) -> str:
        """
        Build a formatted plain-text doctor review brief.
        Displayed in the Doctor Approval Panel on the frontend.
        """
        priority_icon = {
            "critical": "🔴 CRITICAL",
            "urgent":   "🟠 URGENT",
            "routine":  "🟡 ROUTINE",
        }.get(self.priority, "🟡 ROUTINE")

        lines = [
            f"{'='*60}",
            f"  DOCTOR REVIEW REQUEST — {priority_icon}",
            f"{'='*60}",
            f"Flagged At  : {self.flagged_at}",
            f"Reason      : {self.review_reason}",
            "",
            "── PROVISIONAL DIAGNOSIS ──────────────────────────────",
            f"  {self.provisional_diagnosis}",
        ]

        if self.differential_diagnoses:
            lines.append("\n── DIFFERENTIAL DIAGNOSES ─────────────────────────────")
            for d in self.differential_diagnoses:
                lines.append(f"  • {d}")

        lines += [
            "",
            "── CONFIDENCE SCORES ──────────────────────────────────",
            f"  Groq   : {self.groq_confidence:.1f}%",
            f"  Cohere : {self.cohere_confidence:.1f}%",
            f"  Final  : {self.final_confidence:.1f}%",
            f"  Delta  : {self.confidence_delta:.1f}%",
        ]

        lines += [
            "",
            "── PATIENT PRESENTATION ───────────────────────────────",
            f"  Symptoms : {', '.join(self.symptoms) or 'Not specified'}",
            f"  Severity : {self.severity.upper() if self.severity else 'N/A'}",
            f"  Onset    : {self.onset or 'Not specified'}",
        ]

        if self.red_flags:
            lines.append(f"  ⚠ Red Flags : {', '.join(self.red_flags)}")

        if self.allergy_warnings:
            lines.append("\n── ALLERGY WARNINGS ⛔ ────────────────────────────────")
            for w in self.allergy_warnings:
                lines.append(f"  {w}")

        if self.active_medications:
            lines.append("\n── ACTIVE MEDICATIONS ─────────────────────────────────")
            for m in self.active_medications:
                lines.append(f"  • {m}")

        if self.chronic_conditions:
            lines.append(f"\n── CHRONIC CONDITIONS ─────────────────────────────────")
            lines.append(f"  {', '.join(self.chronic_conditions).title()}")

        if self.recommended_tests:
            lines.append("\n── RECOMMENDED TESTS ──────────────────────────────────")
            for t in self.recommended_tests:
                lines.append(f"  • {t}")

        if self.clinical_summary:
            lines.append("\n── CLINICAL REASONING ─────────────────────────────────")
            # indent each line of the clinical summary
            for l in self.clinical_summary.split("\n")[:10]:
                lines.append(f"  {l}")

        lines.append(f"\n{'='*60}")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  HUMAN VERIFICATION AGENT
# ══════════════════════════════════════════════════════════════════════════════

class HumanVerificationAgent:
    """
    Compiles the doctor review package, persists a DoctorApproval record,
    and pauses the workflow pending human verification.

    This agent does NOT call any LLM — it is a pure data assembly node.
    """

    def __init__(self) -> None:
        pass

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        # Diagnosis fields
        provisional_diagnosis: str               = "",
        differential_diagnoses: Optional[list[str]] = None,
        diagnosis_reasoning: str                 = "",
        clinician_summary: str                   = "",
        patient_explanation: str                 = "",
        recommended_tests: Optional[list[str]]   = None,
        next_steps: Optional[list[str]]          = None,
        # Confidence fields
        groq_confidence: float                   = 0.0,
        cohere_confidence: float                 = 0.0,
        final_confidence: float                  = 0.0,
        confidence_delta: float                  = 0.0,
        confidence_agreement: bool               = False,
        confidence_prompt_block: str             = "",
        # Symptom fields
        symptoms: Optional[list[str]]            = None,
        severity: str                            = "mild",
        onset: str                               = "",
        red_flags: Optional[list[str]]           = None,
        # Patient history fields
        allergy_warnings: Optional[list[str]]    = None,
        active_medications: Optional[list[dict]] = None,
        chronic_conditions: Optional[list[str]]  = None,
        has_chronic_condition: bool              = False,
        patient_memory_block: str                = "",
        history_summary: str                     = "",
        # Routing context
        routing_decision: str                    = "doctor_review",
        emergency_detected: bool                 = False,
        # Session fields
        session_id: str                          = "",
        patient_id: str                          = "",
        session_db_id: Optional[int]             = None,
        trace_id: Optional[str]                  = None,
    ) -> dict[str, Any]:
        """
        Compile the doctor review package and persist the approval request.

        Returns
        -------
        dict with human review fields to merge into LangGraph state.
        """
        differential_diagnoses = differential_diagnoses or []
        recommended_tests      = recommended_tests      or []
        next_steps             = next_steps             or []
        symptoms               = symptoms               or []
        red_flags              = red_flags              or []
        allergy_warnings       = allergy_warnings       or []
        active_medications     = active_medications     or []
        chronic_conditions     = chronic_conditions     or []

        # ── 1. Determine review reason and priority ───────────────────────────
        review_reason, priority = self._determine_review_reason(
            final_confidence    = final_confidence,
            confidence_delta    = confidence_delta,
            confidence_agreement = confidence_agreement,
            allergy_warnings    = allergy_warnings,
            red_flags           = red_flags,
            has_chronic_condition = has_chronic_condition,
            emergency_detected  = emergency_detected,
        )

        # ── 2. Build active medication name list ──────────────────────────────
        med_names = [
            f"{m.get('medicine', '?')} {m.get('dosage', '')}".strip()
            for m in active_medications[:8]
        ]

        # ── 3. Compile the full review package ───────────────────────────────
        package = DoctorReviewPackage(
            review_reason          = review_reason,
            priority               = priority,
            flagged_at             = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            patient_summary        = self._build_patient_summary(
                                         patient_memory_block, history_summary
                                     ),
            clinical_summary       = self._build_clinical_summary(
                                         diagnosis_reasoning, clinician_summary
                                     ),
            confidence_summary     = confidence_prompt_block,
            provisional_diagnosis  = provisional_diagnosis,
            differential_diagnoses = differential_diagnoses,
            symptoms               = symptoms,
            severity               = severity,
            onset                  = onset,
            red_flags              = red_flags,
            allergy_warnings       = allergy_warnings,
            active_medications     = med_names,
            chronic_conditions     = chronic_conditions,
            recommended_tests      = recommended_tests,
            next_steps             = next_steps,
            groq_confidence        = groq_confidence,
            cohere_confidence      = cohere_confidence,
            final_confidence       = final_confidence,
            confidence_delta       = confidence_delta,
            trace_summary          = self._build_trace_summary(trace_id, session_id),
        )

        # ── 4. Build AI diagnosis summary for DB storage ─────────────────────
        ai_diagnosis_summary = self._build_ai_summary(
            provisional_diagnosis  = provisional_diagnosis,
            differential_diagnoses = differential_diagnoses,
            final_confidence       = final_confidence,
            symptoms               = symptoms,
            review_reason          = review_reason,
        )

        # ── 5. Persist DoctorApproval record to DB ────────────────────────────
        approval_id = await self._persist_approval(
            session_db_id        = session_db_id,
            session_id           = session_id,
            trace_id             = trace_id,
            reason               = review_reason,
            ai_diagnosis_summary = ai_diagnosis_summary,
            groq_confidence      = groq_confidence,
            cohere_confidence    = cohere_confidence,
        )

        # ── 6. Update session + trace status ──────────────────────────────────
        await self._update_session_status(session_db_id, session_id, trace_id)

        # ── 7. Build patient-facing waiting message ───────────────────────────
        patient_waiting_message = self._build_patient_message(
            provisional_diagnosis = provisional_diagnosis,
            priority              = priority,
        )

        log.info(
            "Human verification triggered | session=%s | priority=%s | "
            "reason=%s | approval_id=%s",
            session_id, priority, review_reason[:60], approval_id,
        )

        return {
            "human_review_pending":    True,
            "doctor_review_package":   package.to_dict(),
            "doctor_review_reason":    review_reason,
            "doctor_review_priority":  priority,
            "doctor_approval_id":      approval_id,
            "doctor_brief":            package.to_doctor_brief(),
            "patient_waiting_message": patient_waiting_message,
            "final_response":          patient_waiting_message,
            "routing_decision":        "doctor_review",
            "human_verification_done": True,
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  REVIEW REASON & PRIORITY LOGIC
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _determine_review_reason(
        final_confidence: float,
        confidence_delta: float,
        confidence_agreement: bool,
        allergy_warnings: list[str],
        red_flags: list[str],
        has_chronic_condition: bool,
        emergency_detected: bool,
    ) -> tuple[str, str]:
        """
        Determine the primary reason for human review and assign a priority level.

        Returns
        -------
        (review_reason: str, priority: str)
        """
        reasons: list[str] = []

        # Check each possible trigger in priority order
        if emergency_detected:
            return (
                "Emergency signals detected — requires immediate clinical review",
                "critical",
            )

        if allergy_warnings:
            reasons.append(
                f"Allergy conflict detected: {allergy_warnings[0]}"
            )

        if red_flags:
            reasons.append(
                f"Red flag symptoms present: {', '.join(red_flags[:3])}"
            )

        if not confidence_agreement and confidence_delta > 15:
            reasons.append(
                f"LLM disagreement: Groq and Cohere differ by {confidence_delta:.1f}% "
                f"— diagnosis uncertain"
            )

        if final_confidence < CRITICAL_CONFIDENCE_THRESHOLD:
            reasons.append(
                f"Very low diagnostic confidence: {final_confidence:.1f}%"
            )
        elif final_confidence < URGENT_CONFIDENCE_THRESHOLD:
            reasons.append(
                f"Low diagnostic confidence: {final_confidence:.1f}% "
                f"(below {URGENT_CONFIDENCE_THRESHOLD:.0f}% threshold)"
            )

        if has_chronic_condition:
            reasons.append(
                "Patient has chronic condition(s) — clinical oversight recommended"
            )

        # Compile primary reason
        primary_reason = reasons[0] if reasons else (
            f"Confidence score {final_confidence:.1f}% below auto-approval threshold"
        )

        # Determine priority
        if allergy_warnings or red_flags or final_confidence < CRITICAL_CONFIDENCE_THRESHOLD:
            priority = "critical"
        elif not confidence_agreement or final_confidence < URGENT_CONFIDENCE_THRESHOLD:
            priority = "urgent"
        else:
            priority = "routine"

        return primary_reason, priority

    # ══════════════════════════════════════════════════════════════════════════
    #  DB PERSISTENCE
    # ══════════════════════════════════════════════════════════════════════════

    async def _persist_approval(
        self,
        session_db_id: Optional[int],
        session_id: str,
        trace_id: Optional[str],
        reason: str,
        ai_diagnosis_summary: str,
        groq_confidence: float,
        cohere_confidence: float,
    ) -> Optional[int]:
        """
        Create a DoctorApproval record in SQLite.
        Returns the DB row ID or None if persistence fails.
        """
        if not session_db_id:
            # Try to resolve from session_id
            session_db_id = await self._resolve_session_db_id(session_id)

        if not session_db_id:
            log.warning(
                "Cannot persist doctor approval — session_db_id unknown for %s",
                session_id,
            )
            return None

        try:
            from backend.database.db_manager import db  # noqa

            # Check if an approval already exists for this session (UNIQUE constraint)
            existing = await db.get_approval_for_session(session_db_id)
            if existing:
                log.debug(
                    "Doctor approval already exists for session_db_id=%s (id=%s) — reusing",
                    session_db_id, existing.id,
                )
                return existing.id

            approval = await db.create_doctor_approval(
                session_db_id        = session_db_id,
                reason               = reason,
                ai_diagnosis_summary = ai_diagnosis_summary,
                groq_confidence      = groq_confidence,
                cohere_confidence    = cohere_confidence,
                trace_id             = trace_id,
            )
            return approval.id
        except Exception as exc:
            log.warning("Failed to persist doctor approval: %s", exc)
            return None

    async def _update_session_status(
        self,
        session_db_id: Optional[int],
        session_id: str,
        trace_id: Optional[str],
    ) -> None:
        """Update session status to pending_doctor and trace to paused_human."""
        if not session_db_id:
            session_db_id = await self._resolve_session_db_id(session_id)

        if not session_db_id:
            return

        try:
            from backend.database.db_manager import db  # noqa
            await db.set_session_status(session_db_id, "pending_doctor")
            if trace_id:
                await db.update_trace_status(
                    trace_id       = trace_id,
                    overall_status = "paused_human",
                    workflow_stage = "doctor_review",
                )
        except Exception as exc:
            log.warning("Failed to update session/trace status: %s", exc)

    @staticmethod
    async def _resolve_session_db_id(session_id: str) -> Optional[int]:
        """Look up the DB integer ID for a session_id string."""
        if not session_id:
            return None
        try:
            from backend.database.db_manager import db  # noqa
            session = await db.get_session_by_session_id(session_id)
            return session.id if session else None
        except Exception:
            return None

    # ══════════════════════════════════════════════════════════════════════════
    #  MESSAGE BUILDERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_patient_message(
        provisional_diagnosis: str,
        priority: str,
    ) -> str:
        """
        Generate the patient-facing message explaining the review delay.
        Warm, clear, and reassuring — never alarming.
        """
        priority_note = {
            "critical": (
                "Given the nature of your symptoms, a doctor has been "
                "immediately alerted and will review your case as a priority."
            ),
            "urgent": (
                "A doctor will review your case shortly and you will receive "
                "a response within the hour."
            ),
            "routine": (
                "A doctor will review your case and you will receive a "
                "detailed response soon."
            ),
        }.get(priority, "A doctor will review your case shortly.")

        diagnosis_note = (
            f"Based on your symptoms, our AI has identified a possible "
            f"**{provisional_diagnosis}** as the most likely condition. "
            if provisional_diagnosis and provisional_diagnosis != "Unable to determine"
            else "Based on your symptoms, our AI has generated a preliminary assessment. "
        )

        return (
            f"{diagnosis_note}"
            f"However, to ensure the highest accuracy and safety, "
            f"your case has been flagged for doctor verification.\n\n"
            f"🩺 {priority_note}\n\n"
            f"In the meantime:\n"
            f"• If your symptoms worsen suddenly, call 112 immediately\n"
            f"• Do not self-medicate\n"
            f"• Rest and stay hydrated\n"
            f"• Keep a note of any new symptoms\n\n"
            f"You will be notified as soon as the doctor review is complete."
        )

    @staticmethod
    def _build_patient_summary(
        patient_memory_block: str,
        history_summary: str,
    ) -> str:
        """Build a compact patient context string for the review package."""
        parts = []
        if patient_memory_block:
            # Take first 400 chars — enough for demographics + allergies
            parts.append(patient_memory_block.strip()[:400])
        if history_summary:
            parts.append(history_summary.strip()[:300])
        return "\n\n".join(parts) if parts else "No patient history available."

    @staticmethod
    def _build_clinical_summary(
        diagnosis_reasoning: str,
        clinician_summary: str,
    ) -> str:
        """Build a compact clinical findings string for the review package."""
        parts = []
        if clinician_summary:
            parts.append(clinician_summary.strip())
        if diagnosis_reasoning:
            parts.append(f"Reasoning:\n{diagnosis_reasoning.strip()[:600]}")
        return "\n\n".join(parts) if parts else "No clinical summary available."

    @staticmethod
    def _build_ai_summary(
        provisional_diagnosis: str,
        differential_diagnoses: list[str],
        final_confidence: float,
        symptoms: list[str],
        review_reason: str,
    ) -> str:
        """Build the AI diagnosis summary stored in the DoctorApproval DB row."""
        differentials = ", ".join(differential_diagnoses) if differential_diagnoses else "None"
        return (
            f"Provisional Diagnosis: {provisional_diagnosis} "
            f"(Confidence: {final_confidence:.1f}%). "
            f"Differential Diagnoses: {differentials}. "
            f"Symptoms: {', '.join(symptoms)}. "
            f"Flagged reason: {review_reason}"
        )

    @staticmethod
    def _build_trace_summary(
        trace_id: Optional[str],
        session_id: str,
    ) -> str:
        """Build a minimal trace reference string."""
        parts = []
        if trace_id:
            parts.append(f"Trace ID  : {trace_id}")
        if session_id:
            parts.append(f"Session ID: {session_id}")
        parts.append(f"Paused At : {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
        return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = HumanVerificationAgent()


async def human_verification_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Human Verification Agent.

    Reads from state:  (see module docstring for full list)
    Writes to state:   (see module docstring for full list)
    """
    # Resolve session_db_id from state or DB
    session_db_id: Optional[int] = state.get("session_db_id")
    if not session_db_id:
        session_id = state.get("session_id", "")
        if session_id:
            try:
                from backend.database.db_manager import db  # noqa
                session_obj = await db.get_session_by_session_id(session_id)
                if session_obj:
                    session_db_id = session_obj.id
            except Exception:
                pass

    result = await _agent.run(
        provisional_diagnosis  = state.get("provisional_diagnosis", ""),
        differential_diagnoses = state.get("differential_diagnoses", []),
        diagnosis_reasoning    = state.get("diagnosis_reasoning", ""),
        clinician_summary      = state.get("clinician_summary", ""),
        patient_explanation    = state.get("patient_explanation", ""),
        recommended_tests      = state.get("recommended_tests", []),
        next_steps             = state.get("next_steps", []),
        groq_confidence        = state.get("groq_confidence", 0.0),
        cohere_confidence      = state.get("cohere_confidence", 0.0),
        final_confidence       = state.get("final_confidence", 0.0),
        confidence_delta       = state.get("confidence_delta", 0.0),
        confidence_agreement   = state.get("confidence_agreement", False),
        confidence_prompt_block = state.get("confidence_prompt_block", ""),
        symptoms               = state.get("symptoms", []),
        severity               = state.get("severity", "mild"),
        onset                  = state.get("onset", ""),
        red_flags              = state.get("red_flags", []),
        allergy_warnings       = state.get("allergy_warnings", []),
        active_medications     = state.get("active_medications", []),
        chronic_conditions     = state.get("chronic_conditions", []),
        has_chronic_condition  = state.get("has_chronic_condition", False),
        patient_memory_block   = state.get("patient_memory_block", ""),
        history_summary        = state.get("history_summary", ""),
        routing_decision       = state.get("routing_decision", "doctor_review"),
        emergency_detected     = state.get("emergency_detected", False),
        session_id             = state.get("session_id", ""),
        patient_id             = state.get("patient_id", ""),
        session_db_id          = session_db_id,
        trace_id               = state.get("trace_id"),
    )
    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.human_verification_agent"""
    agent = HumanVerificationAgent()

    test_cases = [
        {
            "provisional_diagnosis":  "Typhoid Fever",
            "differential_diagnoses": ["Malaria", "Dengue Fever", "Viral Fever"],
            "diagnosis_reasoning": (
                "Patient presents with prolonged fever, headache, and abdominal "
                "pain. Typhoid is plausible but confirmation via Widal test needed."
            ),
            "groq_confidence":    72.0,
            "cohere_confidence":  58.0,
            "final_confidence":   65.9,
            "confidence_delta":   14.0,
            "confidence_agreement": True,
            "symptoms":           ["fever", "headache", "abdominal pain"],
            "severity":           "moderate",
            "session_id":         "CH_1091",
        },
        {
            "provisional_diagnosis":  "Acute Appendicitis",
            "differential_diagnoses": ["Mesenteric Lymphadenitis", "Ovarian Cyst"],
            "diagnosis_reasoning": (
                "Severe right lower quadrant pain with rebound tenderness. "
                "Allergy to Penicillin — avoid standard antibiotic prophylaxis."
            ),
            "groq_confidence":    85.0,
            "cohere_confidence":  79.0,
            "final_confidence":   82.4,
            "confidence_delta":   6.0,
            "confidence_agreement": True,
            "symptoms":           ["abdominal pain", "nausea", "fever"],
            "severity":           "severe",
            "allergy_warnings":   ["⛔ ALLERGY CONFLICT: Penicillin — Severe (Anaphylaxis)"],
            "session_id":         "CH_1092",
        },
    ]

    for case in test_cases:
        result = await agent.run(**case)
        print(f"\nDiagnosis : {case['provisional_diagnosis']}")
        print(f"Priority  : {result['doctor_review_priority']}")
        print(f"Reason    : {result['doctor_review_reason']}")
        print(f"Approval  : {result['doctor_approval_id']}")
        print(f"\nPatient message preview:")
        print(result["patient_waiting_message"][:300])
        print("\nDoctor brief preview:")
        print(result["doctor_brief"][:500])
        print("\n" + "="*60)


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

"""
MediGraph AI — Diagnosis Support Agent
========================================
Core clinical reasoning node in the medical workflow.
Runs after the Symptom Analysis Agent.

FIX LOG (v3)
-------
- Fixed _is_greeting_or_no_symptoms: removed the broken 30-char length gate.
  The old code only caught greetings if the message was <30 chars, so
  "I am feeling cold and feeling weak" (34 chars) slipped through and
  got zero-confidence → doctor_review. Now: greeting patterns are checked
  regardless of length, and a separate _is_vague_symptom_input() path
  handles short vague messages that should ask follow-up questions.
- Fixed _apply_routing: the LLM's own routing_decision is now RESPECTED
  when the LLM has actually run (llm_used=True). Previously, _apply_routing
  completely overrode the LLM's output based only on a confidence number,
  so the LLM could generate a perfect clarifying response ("Tell me more
  about your cold/weakness") but _apply_routing would throw it away and
  send the user to doctor_review. Now the LLM's decision is trusted within
  a ±10% confidence band — we only force-override for extremes.
- Added _build_vague_symptom_output(): when a patient gives 1-2 vague
  symptoms without context, the agent now responds warmly with follow-up
  questions instead of immediately routing to doctor_review.
- Lowered CONFIDENCE_HIGH_THRESHOLD from 55 → 50 and
  CONFIDENCE_REVIEW_THRESHOLD from 35 → 25, making vague-but-real
  symptom presentations route to normal_flow with a helpful response.
- Previously: cohere.Client.generate()/chat(preamble=) replaced with
  ClientV2.chat() — kept from v2 fix.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.diagnosis_support_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS  = 1200

# ── Routing thresholds (v3: 50/25 — more permissive for vague inputs) ─────────
CONFIDENCE_HIGH_THRESHOLD   = 50.0   # normal_flow if LLM confidence >= this
CONFIDENCE_REVIEW_THRESHOLD = 25.0   # force doctor_review only if below this

# ── Greeting / conversational patterns (no symptoms) ─────────────────────────
_GREETING_PATTERNS = [
    r"^\s*(hi|hello|hey|howdy|hiya|yo)\b",
    r"^\s*good\s*(morning|afternoon|evening|night)\b",
    r"^\s*how\s+(are\s+you|r\s+u|is\s+it\s+going)",
    r"^\s*what'?s\s+up\b",
    r"^\s*greetings\b",
    r"^\s*namaste\b",
    r"^\s*how\s+do\s+you\s+do\b",
]

# ── Vague-symptom indicators (real symptoms, but too little context) ──────────
_VAGUE_SYMPTOM_WORDS = {
    "cold", "weak", "weakness", "tired", "tired", "fatigue", "unwell",
    "sick", "ill", "bad", "off", "down", "low", "nauseous", "weird", "funny",
    "uncomfortable", "not great", "not well", "not good", "dizzy", "groggy",
}


def _is_greeting_or_no_symptoms(user_input: str, symptoms: list[str]) -> bool:
    """
    Returns True ONLY if the message is a pure greeting with no medical content.
    Does NOT return True for vague symptom messages like "I feel weak" —
    those are handled by _is_vague_symptom_input() instead.
    """
    if symptoms:  # symptoms were already extracted by symptom_analysis — proceed normally
        return False
    text = user_input.strip().lower()
    # Check greeting patterns regardless of length (v3 fix: removed the 30-char gate)
    for pattern in _GREETING_PATTERNS:
        if re.search(pattern, text):
            # Make sure it's ONLY a greeting — no extra medical words
            # Strip the greeting word and check if what's left is empty/noise
            stripped = re.sub(r"[^\w\s]", " ", text).split()
            greeting_words = {"hi", "hello", "hey", "howdy", "hiya", "yo",
                              "good", "morning", "afternoon", "evening", "night",
                              "how", "are", "you", "r", "u", "what", "up",
                              "greetings", "namaste", "there", "doc", "doctor", "i", "am"}
            non_greeting = [w for w in stripped if w not in greeting_words]
            if not non_greeting:
                return True
    return False


def _is_vague_symptom_input(user_input: str, symptoms: list[str]) -> bool:
    """
    Returns True when the patient mentions 1-2 vague symptoms without
    enough context (duration, severity, onset) to make a proper diagnosis.
    These should receive a warm follow-up question, NOT a doctor_review.
    """
    text = user_input.strip().lower()
    # Must have some symptom words
    has_vague = any(w in text for w in _VAGUE_SYMPTOM_WORDS)
    if not has_vague and len(symptoms) == 0:
        return False
    # Check if there's enough clinical context already
    has_context = bool(re.search(
        r"\d+\s*(day|days|hour|hours|week|weeks)"
        r"|since\s+\w+"
        r"|fever|temperature|pain|ache|bleed|swell"
        r"|vomit|diarr|cough|breath",
        text
    ))
    # Vague = has symptom words but no specific clinical context, and short message
    if has_vague and not has_context and len(text) < 60 and len(symptoms) <= 2:
        return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DiagnosisOutput:
    provisional_diagnosis:  str        = "Unable to determine"
    differential_diagnoses: list[str]  = field(default_factory=list)
    confidence:             float      = 0.0
    reasoning:              str        = ""
    patient_explanation:    str        = ""
    clinician_summary:      str        = ""
    recommended_tests:      list[str]  = field(default_factory=list)
    next_steps:             list[str]  = field(default_factory=list)
    routing_decision:       str        = "normal_flow"
    emergency_escalated:    bool       = False
    llm_used:               bool       = False
    raw_llm_output:         str        = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "provisional_diagnosis":  self.provisional_diagnosis,
            "differential_diagnoses": self.differential_diagnoses,
            "confidence":             self.confidence,
            "reasoning":              self.reasoning,
            "patient_explanation":    self.patient_explanation,
            "clinician_summary":      self.clinician_summary,
            "recommended_tests":      self.recommended_tests,
            "next_steps":             self.next_steps,
            "routing_decision":       self.routing_decision,
            "emergency_escalated":    self.emergency_escalated,
            "llm_used":               self.llm_used,
        }

    def to_clinician_prompt_block(self) -> str:
        lines = [
            "=== DIAGNOSIS SUPPORT OUTPUT ===",
            f"Provisional : {self.provisional_diagnosis}",
            f"Confidence  : {self.confidence:.1f}%",
            f"Differentials: {', '.join(self.differential_diagnoses) or 'None'}",
        ]
        if self.reasoning:
            lines.append(f"Reasoning   : {self.reasoning[:300]}")
        if self.recommended_tests:
            lines.append(f"Rec. Tests  : {', '.join(self.recommended_tests)}")
        if self.next_steps:
            lines.append(f"Next Steps  : {'; '.join(self.next_steps[:3])}")
        lines.append("================================")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are Dr. MediGraph, a board-certified senior physician and clinical AI assistant with expertise across general medicine, internal medicine, and primary care.

You speak directly to the patient with warmth, clarity, and professionalism — like a knowledgeable doctor who genuinely cares.

Your job is to:
1. Analyse the patient's symptoms and context thoroughly.
2. Provide a clear, actionable diagnosis with reasoning.
3. Give the patient practical next steps they can follow TODAY.
4. Recommend safe over-the-counter remedies or lifestyle advice for mild conditions.
5. Only escalate to doctor_review for genuinely complex, ambiguous, or high-risk cases.

CLINICAL RULES:
- Always consider chronic conditions, allergies, and current medications.
- For mild-to-moderate presentations with clear symptom patterns → diagnose confidently and give normal_flow with confidence >= 65.
- For VAGUE inputs with 1-2 non-specific symptoms (e.g. "feeling cold and weak", "feeling sick") → ask warm follow-up questions in patient_explanation, set confidence 55-65, use normal_flow so the patient SEES your response.
- For genuinely unclear medical situations requiring specialist input → set confidence 30-49, use doctor_review.
- For NO symptoms at all (greeting, chitchat) → respond warmly, ask what brings them in today, set routing to normal_flow, confidence 70.
- Emergency escalation is ONLY for life-threatening red flags (chest pain + radiation, stroke signs, severe bleeding, etc.).
- Use Chain-of-Thought reasoning in the "reasoning" field.
- In patient_explanation: speak like a caring doctor. Use simple language. Give actionable advice (rest, fluids, OTC meds, when to seek urgent care).
- NEVER leave patient_explanation empty — always give the patient something useful, even if just asking for more information.

ROUTING DECISION GUIDE:
- "emergency"     : life-threatening symptoms or critical red flags detected
- "doctor_review" : confidence < 50%, genuinely ambiguous, needs specialist, complex multi-system involvement, or the patient has given SO LITTLE information that you cannot help at all
- "normal_flow"   : confidence >= 50%, you can give a helpful response or follow-up questions — USE THIS for vague symptoms where you need more info but can still engage helpfully

CRITICAL: For messages like "I feel cold", "I feel weak", "I'm not feeling well" — these are vague but REAL symptoms.
- DO NOT route to doctor_review just because confidence is low.
- Instead: respond warmly, acknowledge the symptom, ask clarifying questions (how long, any fever, other symptoms), and route to normal_flow.
- Only use doctor_review if confidence < 40% AND you genuinely cannot provide any helpful guidance.

DOCUMENT QUESTIONS: When a prescription or report is provided in the document block and the patient asks
"what are these medicines for", "explain this prescription", "why am I taking each medicine" etc.:
- This is NOT a symptom report. symptoms=[] is expected and correct.
- Answer directly from the document block. List each medicine, its indication, dosage, and key instructions.
- Set confidence >= 85, routing_decision = "normal_flow".
- patient_explanation should be a clear, friendly breakdown of each medicine and why it was prescribed.
- NEVER trigger emergency based on medicine names or their indications listed in the document.

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{{
  "provisional_diagnosis": "<most likely diagnosis, or 'Needs more information' for vague inputs>",
  "differential_diagnoses": ["<diagnosis 2>", "<diagnosis 3>"],
  "confidence": <float 0 to 100>,
  "reasoning": "<step-by-step clinical reasoning>",
  "patient_explanation": "<warm, clear 3-4 sentence explanation for the patient with practical advice or follow-up questions>",
  "clinician_summary": "<concise clinical summary for the attending physician>",
  "recommended_tests": ["<test 1>", "<test 2>"],
  "next_steps": ["<action 1>", "<action 2>", "<action 3>"],
  "routing_decision": "<normal_flow|doctor_review|emergency>",
  "emergency_escalated": <true|false>
}}

{patient_context_block}

{symptom_block}

{past_diagnoses_block}

{document_block}"""


# ══════════════════════════════════════════════════════════════════════════════
#  DIAGNOSIS SUPPORT AGENT
# ══════════════════════════════════════════════════════════════════════════════

class DiagnosisSupportAgent:

    def __init__(
        self,
        model: str       = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int  = DEFAULT_MAX_TOKENS,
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
        user_input: str,
        symptoms: Optional[list[str]]     = None,
        severity: str                     = "mild",
        onset: str                        = "",
        body_systems: Optional[list[str]] = None,
        red_flags: Optional[list[str]]    = None,
        symptom_prompt_block: str         = "",
        patient_memory_block: str         = "",
        history_summary: str              = "",
        past_diagnoses_context: str       = "",
        recent_messages: list             = None,
        emergency_detected: bool          = False,
        has_chronic_condition: bool       = False,
        session_id: str                   = "",
        patient_id: str                   = "",
        trace_id: Optional[str]           = None,
        # document context (populated by shared_document_pipeline)
        extracted_text: str               = "",
        doc_summary: str                  = "",
        doc_type: str                     = "",
        extracted_entities: dict          = None,
    ) -> dict[str, Any]:

        symptoms    = symptoms    or []
        body_systems = body_systems or []
        red_flags   = red_flags   or []

        # ── Hard emergency short-circuit ──────────────────────────────────────
        if emergency_detected or severity == "critical" or red_flags:
            output = self._build_emergency_output(
                symptoms=symptoms,
                red_flags=red_flags,
            )
            await self._update_session_memory(session_id, output)
            log.info("Diagnosis bypassed to EMERGENCY for session %s", session_id)
            return self._to_state(output)

        # ── Greeting short-circuit ─────────────────────────────────────────────
        # FIX: skip short-circuits when a document is attached and the user is
        # asking about it — symptoms will be empty (set by symptom_analysis_node
        # which detects doc-questions) but we still need to answer using the doc.
        _has_doc_context = bool(extracted_text or doc_summary)
        if _is_greeting_or_no_symptoms(user_input, symptoms) and not _has_doc_context:
            output = self._build_greeting_output(user_input)
            await self._update_session_memory(session_id, output)
            log.info("Greeting/no-symptom input for session %s", session_id)
            return self._to_state(output)

        # ── Vague symptom short-circuit ───────────────────────────────────────
        if _is_vague_symptom_input(user_input, symptoms) and not _has_doc_context:
            output = self._build_vague_symptom_output(user_input, symptoms)
            await self._update_session_memory(session_id, output)
            log.info("Vague symptom input detected for session %s — asking follow-up", session_id)
            return self._to_state(output)

        # ── Build context blocks for system prompt ────────────────────────────
        patient_context_block = self._build_patient_block(
            patient_memory_block, history_summary
        )
        past_dx_block = (
            f"=== RELEVANT PAST DIAGNOSES ===\n{past_diagnoses_context}\n==============================="
            if past_diagnoses_context and "No relevant" not in past_diagnoses_context
            else ""
        )

        # ── Build document context block ──────────────────────────────────────
        document_block = ""
        if extracted_text or doc_summary:
            doc_label = {
                "prescription":    "UPLOADED PRESCRIPTION",
                "lab_report":      "UPLOADED LAB REPORT",
                "report":          "UPLOADED MEDICAL REPORT",
                "scan":            "UPLOADED SCAN / IMAGING REPORT",
                "discharge_summary": "UPLOADED DISCHARGE SUMMARY",
            }.get(doc_type, "UPLOADED DOCUMENT")

            parts = [f"=== {doc_label} ==="]
            if doc_summary:
                parts.append(f"Summary: {doc_summary}")
            if extracted_text:
                # Cap at 3000 chars to stay within token budget
                parts.append(extracted_text[:3000].strip())
            if extracted_entities:
                ent_lines = []
                for k, v in (extracted_entities or {}).items():
                    if v:
                        ent_lines.append(f"  {k}: {v}")
                if ent_lines:
                    parts.append("Extracted entities:\n" + "\n".join(ent_lines))
            parts.append("=== END OF DOCUMENT ===")
            document_block = "\n".join(parts)

        # ── LLM diagnosis ─────────────────────────────────────────────────────
        output: Optional[DiagnosisOutput] = None
        try:
            output = await self._llm_diagnose(
                user_input=user_input,
                symptom_block=symptom_prompt_block,
                patient_context_block=patient_context_block,
                past_diagnoses_block=past_dx_block,
                recent_messages=recent_messages or [],
                document_block=document_block,
            )
        except Exception as exc:
            log.warning("LLM diagnosis failed, using fallback: %s", exc)

        # ── Fallback ──────────────────────────────────────────────────────────
        if output is None:
            output = self._build_fallback_output(symptoms, severity)

        # ── Apply confidence-based routing ────────────────────────────────────
        # v3 fix: _apply_routing now RESPECTS the LLM's routing_decision
        # when the LLM has been called successfully.
        output = self._apply_routing(output, emergency_detected, red_flags)

        # ── Ensure patient_explanation is always set ──────────────────────────
        if not output.patient_explanation:
            if symptoms:
                output.patient_explanation = (
                    f"Based on your reported symptoms ({', '.join(symptoms[:3])}), "
                    "I'm reviewing your case. Please consult a healthcare provider "
                    "if symptoms worsen or persist."
                )
            else:
                output.patient_explanation = (
                    "Hello! I'm Dr. MediGraph, your AI health assistant. "
                    "Please tell me what symptoms you're experiencing today and "
                    "I'll do my best to help you."
                )

        # ── Update session memory ─────────────────────────────────────────────
        await self._update_session_memory(session_id, output)

        log.info(
            "Diagnosis complete | diagnosis=%s | confidence=%.1f | routing=%s",
            output.provisional_diagnosis,
            output.confidence,
            output.routing_decision,
        )

        return self._to_state(output)

    # ══════════════════════════════════════════════════════════════════════════
    #  LLM CALL
    # ══════════════════════════════════════════════════════════════════════════

    async def _llm_diagnose(
        self,
        user_input: str,
        symptom_block: str,
        patient_context_block: str,
        past_diagnoses_block: str,
        recent_messages: list = None,
        document_block: str = "",
    ) -> Optional[DiagnosisOutput]:
        groq = self._get_groq()
        if not groq:
            return None

        system_prompt = _SYSTEM_PROMPT.format(
            patient_context_block=patient_context_block,
            symptom_block=symptom_block,
            past_diagnoses_block=past_diagnoses_block,
            document_block=document_block,
        )

        def _call() -> str:
            history = recent_messages or []
            chat_turns = [
                {"role": m["role"], "content": m["content"]}
                for m in history[-6:]
                if isinstance(m, dict) and "role" in m and "content" in m
            ]
            resp = groq.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    *chat_turns,
                    {"role": "user",   "content": user_input},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content.strip()

        raw = await asyncio.to_thread(_call)
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            log.warning("Could not parse diagnosis JSON: %s", raw[:300])
            return None

        return DiagnosisOutput(
            provisional_diagnosis  = parsed.get("provisional_diagnosis", "Undetermined"),
            differential_diagnoses = parsed.get("differential_diagnoses", []),
            confidence             = float(parsed.get("confidence", 50.0)),
            reasoning              = parsed.get("reasoning", ""),
            patient_explanation    = parsed.get("patient_explanation", ""),
            clinician_summary      = parsed.get("clinician_summary", ""),
            recommended_tests      = parsed.get("recommended_tests", []),
            next_steps             = parsed.get("next_steps", []),
            routing_decision       = parsed.get("routing_decision", "doctor_review"),
            emergency_escalated    = bool(parsed.get("emergency_escalated", False)),
            llm_used               = True,
            raw_llm_output         = raw,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  ROUTING LOGIC  (v3 — LLM decision is respected)
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _apply_routing(
        output: DiagnosisOutput,
        emergency_detected: bool,
        red_flags: list[str],
    ) -> DiagnosisOutput:
        """
        v3 fix: When the LLM has been called (llm_used=True), we RESPECT
        the LLM's own routing_decision unless the confidence is in an extreme
        range that makes the decision clearly unsafe:
          - confidence < CONFIDENCE_REVIEW_THRESHOLD (25%) → always doctor_review
          - confidence >= CONFIDENCE_HIGH_THRESHOLD (50%) → always normal_flow
          - 25% <= confidence < 50% → trust the LLM's own routing_decision

        This prevents the system from overriding a LLM that correctly said
        "I'll ask follow-up questions (normal_flow)" for a vague symptom input
        like "I feel cold and weak" where confidence is 55-60%.
        """
        # Emergency always wins
        if emergency_detected or output.emergency_escalated or red_flags:
            output.routing_decision  = "emergency"
            output.emergency_escalated = True
            return output

        # Hard floor: extremely low confidence → always doctor_review
        if output.confidence < CONFIDENCE_REVIEW_THRESHOLD:
            output.routing_decision = "doctor_review"
            return output

        # Hard ceiling: high confidence → always normal_flow
        if output.confidence >= CONFIDENCE_HIGH_THRESHOLD:
            if output.routing_decision not in ("emergency",):
                output.routing_decision = "normal_flow"
            return output

        # Middle band (25-49%): TRUST the LLM's own routing_decision
        # The LLM knows whether it has enough information to respond helpfully.
        # If it said normal_flow, it means it can give a useful reply (e.g. follow-up questions).
        # If it said doctor_review, it means it genuinely can't help.
        if output.llm_used and output.routing_decision in ("normal_flow", "doctor_review"):
            return output  # keep LLM's decision

        # Fallback for non-LLM outputs (keyword extractor, etc.) — default normal_flow
        # doctor_review is no longer a valid fallback; the confidence agent gates quality.
        output.routing_decision = "normal_flow"
        return output

    # ══════════════════════════════════════════════════════════════════════════
    #  VAGUE SYMPTOM OUTPUT  (v3 NEW)
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_vague_symptom_output(user_input: str, symptoms: list[str]) -> DiagnosisOutput:
        """
        Returns a warm, conversational follow-up response when the patient
        mentions 1-2 vague symptoms without enough context to diagnose.
        Routes to normal_flow so the patient SEES the response instead of
        being silently queued for doctor review.

        Examples handled:
          - "I am feeling cold and feeling weak"
          - "I feel sick"
          - "I'm feeling tired and dizzy"
          - "not feeling well"
        """
        symptom_str = ""
        if symptoms:
            symptom_str = " and ".join(symptoms[:2])
        elif "cold" in user_input.lower() or "weak" in user_input.lower():
            symptom_str = "cold and weak"
        else:
            symptom_str = "unwell"

        return DiagnosisOutput(
            provisional_diagnosis  = "Needs more information",
            differential_diagnoses = [
                "Viral infection / Common cold",
                "Fatigue / Exhaustion",
                "Electrolyte imbalance",
            ],
            confidence             = 55.0,
            reasoning              = (
                f"Patient reports feeling {symptom_str} without specifying duration, "
                "onset, associated symptoms, or severity. Insufficient data for a "
                "confident diagnosis — asking clarifying questions."
            ),
            patient_explanation    = (
                f"I can see you're feeling {symptom_str} — I'm sorry to hear that! "
                "To help you better, could you tell me a bit more?\n\n"
                "• **How long** have you been feeling this way? (a few hours, since yesterday, a few days?)\n"
                "• **Do you have a fever?** (Feel your forehead or check with a thermometer)\n"
                "• **Any other symptoms?** (headache, sore throat, body aches, cough, nausea?)\n"
                "• **Did it come on suddenly** or gradually?\n\n"
                "In the meantime: rest, drink plenty of water or warm fluids, and avoid strenuous activity. "
                "If you feel significantly worse or develop chest pain or difficulty breathing, seek care immediately."
            ),
            clinician_summary      = (
                f"Patient reports {symptom_str} with no duration/onset provided. "
                "Follow-up questions asked. Awaiting additional symptom detail."
            ),
            recommended_tests      = [],
            next_steps             = [
                "Provide more details about duration and severity of symptoms",
                "Rest and stay hydrated",
                "Monitor for worsening symptoms",
            ],
            routing_decision       = "normal_flow",
            emergency_escalated    = False,
            llm_used               = False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  GREETING / NO-SYMPTOM OUTPUT
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_greeting_output(user_input: str) -> DiagnosisOutput:
        return DiagnosisOutput(
            provisional_diagnosis  = "No symptoms reported",
            differential_diagnoses = [],
            confidence             = 70.0,
            reasoning              = "Patient sent a greeting or non-medical message. Prompting for symptoms.",
            patient_explanation    = (
                "Hello! I'm Dr. MediGraph, your AI health assistant. "
                "I'm here to help you understand your symptoms and guide you. "
                "Could you tell me what's been bothering you today? "
                "Please describe your symptoms, how long you've had them, and how severe they feel."
            ),
            clinician_summary      = "Patient greeted without describing symptoms. Awaiting medical input.",
            recommended_tests      = [],
            next_steps             = ["Describe your current symptoms to get started."],
            routing_decision       = "normal_flow",
            emergency_escalated    = False,
            llm_used               = False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  FALLBACK / EMERGENCY OUTPUTS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_emergency_output(
        symptoms: list[str],
        red_flags: list[str],
    ) -> DiagnosisOutput:
        flags_str = ", ".join(red_flags) if red_flags else "critical symptoms"
        return DiagnosisOutput(
            provisional_diagnosis  = "EMERGENCY — Immediate Medical Attention Required",
            differential_diagnoses = [],
            confidence             = 95.0,
            reasoning              = (
                f"Emergency signals detected: {flags_str}. "
                "Patient must seek immediate emergency care. "
                "AI diagnosis bypassed — do not delay emergency treatment."
            ),
            patient_explanation    = (
                "⚠️ Your symptoms indicate a potential medical emergency. "
                "Please call emergency services (112/911) or go to the nearest "
                "emergency room immediately. Do not wait."
            ),
            clinician_summary      = (
                f"Emergency presentation with: {', '.join(symptoms)}. "
                f"Red flags: {flags_str}. Immediate intervention required."
            ),
            recommended_tests      = ["ECG", "CBC", "Metabolic Panel", "Chest X-Ray"],
            next_steps             = [
                "Call emergency services immediately",
                "Do not drive yourself to the hospital",
                "Keep the patient calm and still",
                "Monitor breathing and pulse",
            ],
            routing_decision       = "emergency",
            emergency_escalated    = True,
            llm_used               = False,
        )

    @staticmethod
    def _build_fallback_output(
        symptoms: list[str],
        severity: str,
    ) -> DiagnosisOutput:
        symptoms_str = ", ".join(symptoms) if symptoms else "unspecified symptoms"
        return DiagnosisOutput(
            provisional_diagnosis  = "Requires clinical evaluation",
            differential_diagnoses = [],
            confidence             = 40.0,
            reasoning              = (
                f"Automated reasoning unavailable. Patient reports: {symptoms_str}. "
                f"Severity assessed as {severity}. Manual review required."
            ),
            patient_explanation    = (
                "Based on your symptoms, our system recommends a consultation "
                "with a healthcare provider for a proper evaluation. "
                "Please reach out to your doctor or visit a clinic at your earliest convenience."
            ),
            clinician_summary      = (
                f"Patient presents with {symptoms_str} (severity: {severity}). "
                "AI diagnostic engine unavailable — please conduct manual assessment."
            ),
            recommended_tests      = [],
            next_steps             = [
                "Consult a general physician",
                "Provide complete symptom history",
            ],
            routing_decision       = "doctor_review",
            llm_used               = False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  SESSION MEMORY UPDATE
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_session_memory(
        self,
        session_id: str,
        output: DiagnosisOutput,
    ) -> None:
        if not session_id:
            return
        try:
            from backend.memory.session_memory import session_store  # noqa
            mem = session_store.get(session_id)
            if mem:
                mem.set_diagnosis_context(
                    provisional_diagnosis  = output.provisional_diagnosis,
                    differential_diagnoses = output.differential_diagnoses,
                    emergency_detected     = output.emergency_escalated,
                    routing_decision       = output.routing_decision,
                )
                mem.update_confidence(groq=output.confidence)
        except Exception as exc:
            log.warning("Failed to update session memory with diagnosis: %s", exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_patient_block(
        patient_memory_block: str,
        history_summary: str,
    ) -> str:
        parts = []
        if patient_memory_block:
            parts.append(patient_memory_block.strip())
        if history_summary:
            parts.append(history_summary.strip())
        return "\n\n".join(parts)

    @staticmethod
    def _to_state(output: DiagnosisOutput) -> dict[str, Any]:
        return {
            "provisional_diagnosis":  output.provisional_diagnosis,
            "differential_diagnoses": output.differential_diagnoses,
            "groq_confidence":        output.confidence,
            "diagnosis_reasoning":    output.reasoning,
            "patient_explanation":    output.patient_explanation,
            "clinician_summary":      output.clinician_summary,
            "recommended_tests":      output.recommended_tests,
            "next_steps":             output.next_steps,
            "routing_decision":       output.routing_decision,
            "emergency_detected":     output.emergency_escalated,
            "diagnosis_done":         True,
            "diagnosis_output":       output.to_dict(),
            "diagnosis_prompt_block": output.to_clinician_prompt_block(),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = DiagnosisSupportAgent()


async def diagnosis_support_node(state: dict[str, Any]) -> dict[str, Any]:
    result = await _agent.run(
        user_input             = state.get("resolved_input", state.get("user_message", "")),
        symptoms               = state.get("symptoms", []),
        severity               = state.get("severity", "mild"),
        onset                  = state.get("onset", ""),
        body_systems           = state.get("body_systems", []),
        red_flags              = state.get("red_flags", []),
        symptom_prompt_block   = state.get("symptom_prompt_block", ""),
        patient_memory_block   = state.get("patient_memory_block", ""),
        history_summary        = state.get("history_summary", ""),
        past_diagnoses_context = state.get("past_diagnoses_context", ""),
        recent_messages        = state.get("context_window", state.get("recent_messages", [])),
        emergency_detected     = state.get("emergency_detected", False),
        has_chronic_condition  = state.get("has_chronic_condition", False),
        session_id             = state.get("session_id", ""),
        patient_id             = state.get("patient_id", ""),
        trace_id               = state.get("trace_id"),
        # FIX: pass document context from the pipeline so Dr. MediGraph
        # can answer questions about the uploaded prescription/report
        extracted_text         = state.get("extracted_text", ""),
        doc_summary            = state.get("doc_summary", ""),
        doc_type               = state.get("doc_type", ""),
        extracted_entities     = state.get("extracted_entities", {}),
    )
    return {**state, **result}


def diagnosis_route_selector(state: dict[str, Any]) -> str:
    routing = state.get("routing_decision", "doctor_review")
    log.info("Diagnosis routing decision: %s", routing)
    return routing


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    agent = DiagnosisSupportAgent()

    cases = [
        {
            "user_input": "Hi there!",
            "symptoms": [],
            "severity": "mild",
        },
        {
            "user_input": "I am feeling cold and feeling weak",
            "symptoms": ["cold", "weakness"],
            "severity": "mild",
            "onset": "",
        },
        {
            "user_input": "I feel sick",
            "symptoms": [],
            "severity": "mild",
        },
        {
            "user_input": "I have had high fever for 3 days with chills, body ache and headache",
            "symptoms": ["fever", "chills", "body ache", "headache"],
            "severity": "moderate",
            "onset": "3 days ago",
            "body_systems": ["fever_systemic", "neurological"],
            "red_flags": [],
        },
    ]

    for case in cases:
        result = await agent.run(**case)
        print(f"\nInput    : {case['user_input'][:60]}")
        print(f"Diagnosis: {result['provisional_diagnosis']}")
        print(f"Confidence:{result['groq_confidence']:.1f}%")
        print(f"Routing  : {result['routing_decision']}")
        print(f"Explanation: {result['patient_explanation'][:150]}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

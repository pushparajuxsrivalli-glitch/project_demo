"""
MediGraph AI — Emergency Detection Agent
==========================================
Handles the emergency routing branch in the medical workflow.
Triggered when:
  - routing_decision == "emergency"
  - severity == "critical"
  - red_flags are present
  - emergency_detected == True from any upstream agent

Responsibilities
----------------
- Perform a final structured emergency triage assessment
- Classify the type of emergency (cardiac, neurological, respiratory, etc.)
- Generate immediate patient-facing safety guidance (call 112/911, etc.)
- Generate a structured clinician-facing emergency brief
- Produce a prioritised list of immediate actions
- Flag if the situation is potentially life-threatening vs urgent-but-stable
- Update session memory with emergency context
- Write all emergency output into LangGraph state so the
  Summarization Agent and Report Generation Agent can use it

Design
------
- Uses Groq (llama-3.3-70b-versatile) for speed — in emergencies every millisecond matters.
- Falls back to a hard-coded rule-based emergency response if the LLM fails
  so the workflow NEVER silently drops an emergency case.
- The system prompt is minimal and direct — no lengthy preamble in emergencies.
- Output is strict JSON.

Emergency categories
--------------------
  cardiac          — chest pain, heart attack, palpitations, no pulse
  neurological     — stroke, seizure, loss of consciousness, severe headache
  respiratory      — can't breathe, choking, asphyxia, SpO2 drop
  hemorrhagic      — severe bleeding, uncontrolled bleeding
  anaphylactic     — severe allergic reaction, throat swelling
  trauma           — fractures, deep wounds, severe burns
  toxicological    — overdose, poisoning
  obstetric        — pregnancy emergency (if relevant)
  general_critical — critical severity without clear category

LangGraph integration
---------------------
Reads from state:
    state["symptoms"]              : list[str]
    state["red_flags"]             : list[str]
    state["severity"]              : str
    state["onset"]                 : str
    state["provisional_diagnosis"] : str
    state["diagnosis_reasoning"]   : str
    state["resolved_input"]        : str
    state["patient_memory_block"]  : str
    state["history_summary"]       : str
    state["session_id"]            : str
    state["patient_id"]            : str
    state["trace_id"]              : str | None

Writes to state:
    state["emergency_category"]        : str
    state["emergency_severity_level"]  : str   (critical | life_threatening | urgent)
    state["emergency_patient_message"] : str
    state["emergency_clinician_brief"] : str
    state["emergency_actions"]         : list[str]
    state["emergency_helplines"]       : list[str]
    state["emergency_done"]            : bool
    state["emergency_output"]          : dict
    state["final_response"]            : str   (patient-facing response)
    state["routing_decision"]          : str   (always "emergency")

Usage (standalone)
------------------
    from backend.agents.emergency_agent import EmergencyAgent

    agent = EmergencyAgent()
    result = await agent.run(
        symptoms=["chest pain", "sweating"],
        red_flags=["chest pain"],
        severity="critical",
        resolved_input="I have severe chest pain radiating to my left arm",
        session_id="CH_1091",
    )
    print(result["emergency_patient_message"])
    print(result["emergency_actions"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.emergency_agent import emergency_node

    graph.add_node("emergency", emergency_node)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.emergency_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS  = 900

# ── Emergency helpline numbers ────────────────────────────────────────────────
# India-centric defaults; adapt as needed
DEFAULT_HELPLINES = [
    "🚨 Emergency Services  : 112",
    "🏥 Ambulance           : 108",
    "🫀 Cardiac Helpline    : 1800-112-122",
    "☎ Police              : 100",
    "🔥 Fire                : 101",
]

# ── Emergency keyword → category map ─────────────────────────────────────────
CATEGORY_MAP: dict[str, list[str]] = {
    "cardiac": [
        "chest pain", "heart attack", "cardiac arrest", "palpitation",
        "left arm pain", "jaw pain", "crushing chest", "no pulse",
    ],
    "neurological": [
        "stroke", "face drooping", "arm weakness", "slurred speech",
        "seizure", "convulsion", "loss of consciousness", "unconscious",
        "sudden severe headache", "worst headache", "confusion", "paralysis",
    ],
    "respiratory": [
        "can't breathe", "cannot breathe", "unable to breathe",
        "gasping for breath", "choking", "airway", "asphyxia",
        "not breathing", "blue lips",
        # Note: "difficulty breathing" and "shortness of breath" are intentionally
        # removed — they appear in negated form ("no difficulty breathing") and
        # cause false positives. Severe cases are caught via "can't breathe" etc.
    ],
    "hemorrhagic": [
        "severe bleeding", "uncontrolled bleeding", "blood in stool",
        "coughing blood", "vomiting blood", "deep wound",
    ],
    "anaphylactic": [
        "anaphylaxis", "throat swelling", "tongue swelling",
        "severe allergic", "hives with breathing",
    ],
    "trauma": [
        "fracture", "broken bone", "severe burn", "deep cut",
        "head injury", "spinal injury",
    ],
    "toxicological": [
        "overdose", "poisoning", "swallowed", "toxic",
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EmergencyOutput:
    """
    Structured output of the Emergency Detection Agent.
    """
    emergency_category:        str        = "general_critical"
    emergency_severity_level:  str        = "life_threatening"
    emergency_patient_message: str        = ""
    emergency_clinician_brief: str        = ""
    emergency_actions:         list[str]  = field(default_factory=list)
    emergency_helplines:       list[str]  = field(default_factory=list)
    llm_used:                  bool       = False
    raw_llm_output:            str        = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "emergency_category":        self.emergency_category,
            "emergency_severity_level":  self.emergency_severity_level,
            "emergency_patient_message": self.emergency_patient_message,
            "emergency_clinician_brief": self.emergency_clinician_brief,
            "emergency_actions":         self.emergency_actions,
            "emergency_helplines":       self.emergency_helplines,
            "llm_used":                  self.llm_used,
        }

    def to_patient_response(self) -> str:
        """
        Build the final patient-facing emergency response string
        that gets stored as state["final_response"].
        """
        lines = [
            self.emergency_patient_message,
            "",
            "⚡ IMMEDIATE ACTIONS REQUIRED:",
        ]
        for i, action in enumerate(self.emergency_actions, 1):
            lines.append(f"  {i}. {action}")

        if self.emergency_helplines:
            lines.append("")
            lines.append("📞 EMERGENCY HELPLINES:")
            for h in self.emergency_helplines:
                lines.append(f"  {h}")

        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are an emergency medical triage AI for MediGraph, an enterprise healthcare platform.

A patient is experiencing a MEDICAL EMERGENCY. Your job is to:
1. Classify the emergency type
2. Provide immediate, clear, life-saving guidance
3. Generate a clinician-facing brief

CRITICAL RULES:
- Be DIRECT and URGENT — no pleasantries, no lengthy explanations
- Always tell the patient to call emergency services FIRST
- Never ask for more information — act on what is provided
- If in doubt, treat as life-threatening
- You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Emergency categories: cardiac | neurological | respiratory | hemorrhagic | anaphylactic | trauma | toxicological | general_critical
Severity levels: life_threatening | critical | urgent

Required JSON format:
{
  "emergency_category": "<category>",
  "emergency_severity_level": "<life_threatening|critical|urgent>",
  "emergency_patient_message": "<2-3 sentence urgent message for the patient — include call 112/911>",
  "emergency_clinician_brief": "<concise clinical brief for the attending physician>",
  "emergency_actions": [
    "<most urgent action first>",
    "<second action>",
    "<third action>",
    "<fourth action>"
  ]
}

Patient context (if available):
{patient_context}"""


# ══════════════════════════════════════════════════════════════════════════════
#  EMERGENCY DETECTION AGENT
# ══════════════════════════════════════════════════════════════════════════════

class EmergencyAgent:
    """
    Performs final emergency triage and generates immediate patient
    safety guidance and clinician briefing.
    """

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
        symptoms: Optional[list[str]]     = None,
        red_flags: Optional[list[str]]    = None,
        severity: str                     = "critical",
        onset: str                        = "",
        provisional_diagnosis: str        = "",
        diagnosis_reasoning: str          = "",
        resolved_input: str               = "",
        patient_memory_block: str         = "",
        history_summary: str              = "",
        session_id: str                   = "",
        patient_id: str                   = "",
        trace_id: Optional[str]           = None,
    ) -> dict[str, Any]:
        """
        Generate emergency triage assessment and immediate guidance.

        Returns
        -------
        dict with emergency fields to merge into LangGraph state.
        """
        symptoms  = symptoms  or []
        red_flags = red_flags or []

        # ── Detect emergency category from keywords ───────────────────────────
        detected_category = self._detect_category(symptoms, red_flags, resolved_input)

        # ── Build context for LLM ─────────────────────────────────────────────
        patient_context = self._build_patient_context(
            patient_memory_block, history_summary
        )

        user_message = self._build_user_message(
            symptoms             = symptoms,
            red_flags            = red_flags,
            severity             = severity,
            onset                = onset,
            provisional_diagnosis = provisional_diagnosis,
            diagnosis_reasoning  = diagnosis_reasoning,
            resolved_input       = resolved_input,
        )

        # ── Try LLM triage ────────────────────────────────────────────────────
        output: Optional[EmergencyOutput] = None
        try:
            output = await self._llm_triage(
                user_message    = user_message,
                patient_context = patient_context,
            )
        except Exception as exc:
            log.warning("LLM emergency triage failed, using rule-based fallback: %s", exc)

        # ── Fallback ──────────────────────────────────────────────────────────
        if output is None:
            output = self._build_fallback_output(
                symptoms          = symptoms,
                red_flags         = red_flags,
                detected_category = detected_category,
            )

        # ── Override category if rule-based detection is more specific ────────
        if detected_category != "general_critical" and output.emergency_category == "general_critical":
            output.emergency_category = detected_category

        # ── Always attach helplines ───────────────────────────────────────────
        output.emergency_helplines = DEFAULT_HELPLINES.copy()

        # ── Update session memory ─────────────────────────────────────────────
        await self._update_session_memory(session_id, output)

        log.warning(
            "EMERGENCY TRIAGE | category=%s | severity=%s | session=%s",
            output.emergency_category,
            output.emergency_severity_level,
            session_id,
        )

        return self._to_state(output)

    # ══════════════════════════════════════════════════════════════════════════
    #  LLM TRIAGE
    # ══════════════════════════════════════════════════════════════════════════

    async def _llm_triage(
        self,
        user_message: str,
        patient_context: str,
    ) -> Optional[EmergencyOutput]:
        groq = self._get_groq()
        if not groq:
            return None

        system_prompt = _SYSTEM_PROMPT.format(
            patient_context=patient_context or "No patient history available."
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model       = self.model,
                messages    = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ],
                temperature = self.temperature,
                max_tokens  = self.max_tokens,
            )
            return resp.choices[0].message.content.strip()

        raw = await asyncio.to_thread(_call)
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        # Handle LLM responses with leading/trailing text around the JSON object
        json_match = re.search(r"\{.*\}", clean, re.DOTALL)
        if json_match:
            clean = json_match.group(0)

        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            log.warning("Could not parse emergency triage JSON: %s", raw[:300])
            return None

        return EmergencyOutput(
            emergency_category        = parsed.get("emergency_category", "general_critical"),
            emergency_severity_level  = parsed.get("emergency_severity_level", "life_threatening"),
            emergency_patient_message = parsed.get("emergency_patient_message", ""),
            emergency_clinician_brief = parsed.get("emergency_clinician_brief", ""),
            emergency_actions         = parsed.get("emergency_actions", []),
            llm_used                  = True,
            raw_llm_output            = raw,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  RULE-BASED CATEGORY DETECTION
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _detect_category(
        symptoms: list[str],
        red_flags: list[str],
        text: str,
    ) -> str:
        """
        Detect emergency category from keywords before calling the LLM.
        Returns the most specific matching category, or 'general_critical'.
        """
        combined = " ".join(symptoms + red_flags + [text]).lower()
        # Strip negated breathing phrases to prevent "no difficulty breathing" → respiratory emergency
        _negations = [
            "no difficulty breathing", "no shortness of breath",
            "not having difficulty", "no trouble breathing", "without difficulty",
        ]
        for neg in _negations:
            combined = combined.replace(neg, "")
        for category, keywords in CATEGORY_MAP.items():
            if any(kw in combined for kw in keywords):
                return category
        return "general_critical"

    # ══════════════════════════════════════════════════════════════════════════
    #  FALLBACK OUTPUT (rule-based, LLM unavailable)
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_fallback_output(
        symptoms: list[str],
        red_flags: list[str],
        detected_category: str,
    ) -> EmergencyOutput:
        """
        Category-specific hard-coded fallback responses.
        Used when the LLM is unavailable — safety must never depend on the LLM.
        """
        symptoms_str = ", ".join(symptoms) if symptoms else "critical symptoms"
        flags_str    = ", ".join(red_flags) if red_flags else "emergency signals"

        # Category-specific patient messages and actions
        category_responses: dict[str, dict] = {
            "cardiac": {
                "patient_message": (
                    "⚠️ You may be experiencing a HEART ATTACK or CARDIAC EMERGENCY. "
                    "Call 112 or 108 IMMEDIATELY. Do not drive yourself. "
                    "Chew an aspirin (325mg) if available and not allergic, and sit down."
                ),
                "actions": [
                    "Call 112 or 108 for an ambulance immediately",
                    "Sit or lie down — do not exert yourself",
                    "Chew one aspirin (325mg) if available and not allergic",
                    "Loosen tight clothing around your chest",
                    "Stay calm and keep someone with you",
                    "Do NOT eat or drink anything else",
                ],
            },
            "neurological": {
                "patient_message": (
                    "⚠️ You may be experiencing a STROKE or NEUROLOGICAL EMERGENCY. "
                    "Call 112 IMMEDIATELY. Note the exact time symptoms started — "
                    "this is critical for treatment. Do not drive."
                ),
                "actions": [
                    "Call 112 immediately — note the time symptoms started",
                    "Do not give food or water — swallowing may be impaired",
                    "Lay the person on their side if unconscious",
                    "Do not leave the person alone",
                    "Keep them calm and still",
                    "Do not give any medication",
                ],
            },
            "respiratory": {
                "patient_message": (
                    "⚠️ You are experiencing a BREATHING EMERGENCY. "
                    "Call 112 IMMEDIATELY. Sit upright, try to stay calm, "
                    "and do not lie down. If you have an inhaler, use it now."
                ),
                "actions": [
                    "Call 112 or 108 immediately",
                    "Sit upright — do NOT lie down",
                    "Use your inhaler or nebulizer if prescribed",
                    "Loosen any tight clothing around your chest and neck",
                    "Open a window for fresh air",
                    "Do not leave the person unattended",
                ],
            },
            "anaphylactic": {
                "patient_message": (
                    "⚠️ This may be ANAPHYLAXIS — a life-threatening allergic reaction. "
                    "Call 112 IMMEDIATELY. If you have an EpiPen, use it NOW on the outer thigh. "
                    "Lie down with your legs elevated unless breathing is difficult."
                ),
                "actions": [
                    "Call 112 immediately",
                    "Administer epinephrine (EpiPen) to outer thigh if available",
                    "Lie down with legs elevated (unless breathing is difficult)",
                    "If breathing is difficult, sit upright",
                    "Do NOT give antihistamines as the primary treatment",
                    "Be ready for a second dose of epinephrine if symptoms return",
                ],
            },
        }

        # Get category-specific response or fall back to generic
        cat_data = category_responses.get(detected_category, {
            "patient_message": (
                f"⚠️ You are experiencing a MEDICAL EMERGENCY ({symptoms_str}). "
                "Call 112 or 108 IMMEDIATELY for an ambulance. "
                "Do not drive yourself to the hospital."
            ),
            "actions": [
                "Call 112 or 108 for an ambulance immediately",
                "Do not drive yourself — wait for emergency services",
                "Keep the person calm and still",
                "Monitor breathing and pulse",
                "Do not give food or water",
                "Stay on the line with emergency services",
            ],
        })

        clinician_brief = (
            f"EMERGENCY PRESENTATION | Category: {detected_category.upper()} | "
            f"Symptoms: {symptoms_str} | Red Flags: {flags_str} | "
            "Requires immediate clinical assessment. AI triage engine used rule-based fallback."
        )

        return EmergencyOutput(
            emergency_category        = detected_category,
            emergency_severity_level  = "life_threatening",
            emergency_patient_message = cat_data["patient_message"],
            emergency_clinician_brief = clinician_brief,
            emergency_actions         = cat_data["actions"],
            llm_used                  = False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  SESSION MEMORY UPDATE
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_session_memory(
        self,
        session_id: str,
        output: EmergencyOutput,
    ) -> None:
        if not session_id:
            return
        try:
            from backend.memory.session_memory import session_store  # noqa
            mem = session_store.get(session_id)
            if mem:
                mem.set_diagnosis_context(
                    emergency_detected = True,
                    routing_decision   = "emergency",
                )
                mem.set(
                    "emergency_category",
                    output.emergency_category,
                )
        except Exception as exc:
            log.warning("Failed to update session memory with emergency: %s", exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_patient_context(
        patient_memory_block: str,
        history_summary: str,
    ) -> str:
        parts = []
        if patient_memory_block:
            parts.append(patient_memory_block.strip()[:600])
        if history_summary:
            parts.append(history_summary.strip()[:400])
        return "\n\n".join(parts)

    @staticmethod
    def _build_user_message(
        symptoms: list[str],
        red_flags: list[str],
        severity: str,
        onset: str,
        provisional_diagnosis: str,
        diagnosis_reasoning: str,
        resolved_input: str,
    ) -> str:
        lines = [
            "EMERGENCY CASE — IMMEDIATE TRIAGE REQUIRED",
            "",
            f"Patient complaint : {resolved_input or 'Not specified'}",
            f"Symptoms          : {', '.join(symptoms) or 'Not specified'}",
            f"Severity          : {severity.upper()}",
            f"Onset             : {onset or 'Not specified'}",
            f"Red Flags         : {', '.join(red_flags) or 'None listed'}",
        ]
        if provisional_diagnosis:
            lines.append(f"Provisional Dx    : {provisional_diagnosis}")
        if diagnosis_reasoning:
            lines.append(f"Dx Reasoning      : {diagnosis_reasoning[:300]}")
        return "\n".join(lines)

    @staticmethod
    def _to_state(output: EmergencyOutput) -> dict[str, Any]:
        """Convert EmergencyOutput to LangGraph state fields."""
        return {
            "emergency_category":        output.emergency_category,
            "emergency_severity_level":  output.emergency_severity_level,
            "emergency_patient_message": output.emergency_patient_message,
            "emergency_clinician_brief": output.emergency_clinician_brief,
            "emergency_actions":         output.emergency_actions,
            "emergency_helplines":       output.emergency_helplines,
            "emergency_done":            True,
            "emergency_output":          output.to_dict(),
            "routing_decision":          "emergency",
            "emergency_detected":        True,
            "final_response":            output.to_patient_response(),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = EmergencyAgent()


async def emergency_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Emergency Detection Agent.

    Reads from state:
        state["symptoms"]              : list[str]
        state["red_flags"]             : list[str]
        state["severity"]              : str
        state["onset"]                 : str
        state["provisional_diagnosis"] : str
        state["diagnosis_reasoning"]   : str
        state["resolved_input"]        : str
        state["patient_memory_block"]  : str
        state["history_summary"]       : str
        state["session_id"]            : str
        state["patient_id"]            : str
        state["trace_id"]              : str | None

    Writes to state:
        state["emergency_category"]        : str
        state["emergency_severity_level"]  : str
        state["emergency_patient_message"] : str
        state["emergency_clinician_brief"] : str
        state["emergency_actions"]         : list[str]
        state["emergency_helplines"]       : list[str]
        state["emergency_done"]            : bool
        state["emergency_output"]          : dict
        state["final_response"]            : str
        state["routing_decision"]          : str
    """
    result = await _agent.run(
        symptoms              = state.get("symptoms", []),
        red_flags             = state.get("red_flags", []),
        severity              = state.get("severity", "critical"),
        onset                 = state.get("onset", ""),
        provisional_diagnosis = state.get("provisional_diagnosis", ""),
        diagnosis_reasoning   = state.get("diagnosis_reasoning", ""),
        resolved_input        = state.get("resolved_input", state.get("user_message", "")),
        patient_memory_block  = state.get("patient_memory_block", ""),
        history_summary       = state.get("history_summary", ""),
        session_id            = state.get("session_id", ""),
        patient_id            = state.get("patient_id", ""),
        trace_id              = state.get("trace_id"),
    )
    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.emergency_agent"""
    agent = EmergencyAgent()

    test_cases = [
        {
            "symptoms":   ["chest pain", "sweating", "left arm pain"],
            "red_flags":  ["chest pain"],
            "severity":   "critical",
            "onset":      "30 minutes ago",
            "resolved_input": "Severe chest pain radiating to my left arm, sweating heavily",
        },
        {
            "symptoms":   ["face drooping", "arm weakness", "slurred speech"],
            "red_flags":  ["face drooping", "arm weakness"],
            "severity":   "critical",
            "onset":      "1 hour ago",
            "resolved_input": "My face is drooping on one side and I can't lift my right arm",
        },
        {
            "symptoms":   ["difficulty breathing", "throat swelling"],
            "red_flags":  ["throat swelling"],
            "severity":   "critical",
            "onset":      "15 minutes ago",
            "resolved_input": "I ate a peanut and now my throat is swelling and I can't breathe properly",
        },
    ]

    for case in test_cases:
        result = await agent.run(**case)
        print(f"\nInput    : {case['resolved_input'][:60]}")
        print(f"Category : {result['emergency_category']}")
        print(f"Severity : {result['emergency_severity_level']}")
        print(f"Actions  : {result['emergency_actions'][:2]}")
        print(f"LLM used : {result['emergency_output']['llm_used']}")
        print("---")
        print(result["final_response"][:300])


if __name__ == "__main__":
    asyncio.run(_demo())

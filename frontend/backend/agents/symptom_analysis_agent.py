"""
MediGraph AI — Symptom Analysis Agent
=======================================
The first LLM-powered node in the medical workflow.
Runs after Patient History Retrieval Agent.

Responsibilities
----------------
- Extract structured symptom data from the user's free-text message:
    * symptom list (normalised names)
    * severity (mild | moderate | severe | critical)
    * onset / duration  ("3 days ago", "since yesterday")
    * affected body systems  (respiratory, cardiovascular, neurological …)
    * associated symptoms  (secondary symptoms mentioned)
    * red-flag signals  (symptoms that suggest emergency / urgent referral)

- Cross-reference extracted symptoms against the patient's:
    * known chronic conditions  (e.g. diabetic + frequent urination = flag)
    * current medications        (e.g. beta-blocker + bradycardia = note)
    * allergy profile

- Produce a structured SymptomAnalysis dataclass written into LangGraph state
  so the Diagnosis Support Agent can consume it without re-parsing

- Update the session's DiagnosisContext with the extracted symptoms and severity

Design
------
- Uses Groq (llama-3.3-70b-versatile) for accuracy on clinical text extraction.
- The system prompt injects the patient memory block and history summary
  so the LLM has full patient context during extraction.
- Falls back to a keyword-based extractor if the LLM call fails so the
  workflow never silently breaks.
- Output is a strict JSON structure — no free-form text — so downstream
  agents can rely on it programmatically.

LangGraph integration
---------------------
Reads from state:
    state["resolved_input"]       : str
    state["patient_memory_block"] : str
    state["patient_context"]      : dict
    state["history_summary"]      : str
    state["has_chronic_condition"]: bool
    state["chronic_conditions"]   : list
    state["session_id"]           : str
    state["trace_id"]             : str | None

Writes to state:
    state["symptoms"]             : list[str]
    state["severity"]             : str
    state["onset"]                : str
    state["body_systems"]         : list[str]
    state["associated_symptoms"]  : list[str]
    state["red_flags"]            : list[str]
    state["symptom_analysis"]     : dict   (full structured output)
    state["emergency_detected"]   : bool   (updated if red flags found)
    state["symptom_analysis_done"]: bool

Usage (standalone)
------------------
    from backend.agents.symptom_analysis_agent import SymptomAnalysisAgent

    agent = SymptomAnalysisAgent()
    result = await agent.run(
        user_input="I have had a high fever for 3 days with chills and body ache",
        patient_memory_block="...",
        history_summary="...",
        session_id="CH_1091",
    )
    print(result["symptoms"])
    print(result["severity"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.symptom_analysis_agent import symptom_analysis_node

    graph.add_node("symptom_analysis", symptom_analysis_node)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.symptom_analysis_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.1          # low temp for structured extraction
DEFAULT_MAX_TOKENS  = 800

# ── Red-flag symptom patterns (always trigger emergency re-check) ─────────────
RED_FLAG_PATTERNS: list[str] = [
    # Cardiac — require qualifying words to avoid false positives
    "chest pain", "crushing chest", "severe chest tightness",
    # Respiratory — explicit distress only; "no difficulty breathing" must NOT match
    "can't breathe", "cannot breathe", "unable to breathe",
    "severe shortness of breath", "gasping for breath",
    # Neurological
    "sudden severe headache", "worst headache of my life",
    "face drooping", "arm weakness", "slurred speech",
    "loss of consciousness", "unconscious", "passed out",
    # Hemorrhagic
    "severe bleeding", "blood in stool", "coughing blood", "vomiting blood",
    # Fever extremes
    "high fever above 104", "temperature 40",
    "stiff neck with fever",
    # Abdominal
    "severe abdominal pain",
    # Neuro-motor
    "seizure", "convulsion",
]

# ── Body system keyword map ───────────────────────────────────────────────────
BODY_SYSTEM_MAP: dict[str, list[str]] = {
    "respiratory":     ["cough", "breathing", "wheeze", "breath", "lung", "chest", "phlegm", "mucus"],
    "cardiovascular":  ["chest pain", "palpitation", "heart", "bp", "blood pressure", "pulse"],
    "neurological":    ["headache", "dizzy", "dizziness", "numbness", "tingling", "confusion", "memory", "seizure"],
    "gastrointestinal":["stomach", "abdomen", "nausea", "vomit", "diarrhea", "constipation", "bowel", "liver"],
    "musculoskeletal": ["joint", "muscle", "back pain", "bone", "knee", "ankle", "shoulder"],
    "dermatological":  ["rash", "skin", "itch", "swelling", "redness", "hives"],
    "endocrine":       ["sugar", "glucose", "thyroid", "diabetes", "insulin", "weight"],
    "urological":      ["urination", "urine", "kidney", "bladder", "burning urine"],
    "fever_systemic":  ["fever", "temperature", "chills", "sweating", "fatigue", "weakness"],
    "ent":             ["ear", "nose", "throat", "sore throat", "tonsil", "sinus"],
    "ophthalmological":["eye", "vision", "blurred", "redness eye"],
}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SymptomAnalysis:
    """
    Structured output of the Symptom Analysis Agent.
    Consumed by the Diagnosis Support Agent and downstream agents.
    """
    symptoms:            list[str]  = field(default_factory=list)
    severity:            str        = "mild"          # mild | moderate | severe | critical
    onset:               str        = ""              # e.g. "3 days ago"
    duration:            str        = ""              # e.g. "ongoing for a week"
    body_systems:        list[str]  = field(default_factory=list)
    associated_symptoms: list[str]  = field(default_factory=list)
    red_flags:           list[str]  = field(default_factory=list)
    chronic_context:     str        = ""              # relevant chronic conditions
    medication_notes:    str        = ""              # notes if current meds are relevant
    llm_used:            bool       = False
    raw_llm_output:      str        = ""

    @property
    def has_red_flags(self) -> bool:
        return len(self.red_flags) > 0

    @property
    def is_emergency(self) -> bool:
        return self.severity == "critical" or self.has_red_flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "symptoms":            self.symptoms,
            "severity":            self.severity,
            "onset":               self.onset,
            "duration":            self.duration,
            "body_systems":        self.body_systems,
            "associated_symptoms": self.associated_symptoms,
            "red_flags":           self.red_flags,
            "chronic_context":     self.chronic_context,
            "medication_notes":    self.medication_notes,
            "has_red_flags":       self.has_red_flags,
            "is_emergency":        self.is_emergency,
            "llm_used":            self.llm_used,
        }

    def to_prompt_string(self) -> str:
        """Format for injection into the Diagnosis Support Agent prompt."""
        lines = [
            "=== EXTRACTED SYMPTOMS ===",
            f"Symptoms    : {', '.join(self.symptoms) or 'None reported'}",
            f"Severity    : {self.severity.upper()}",
            f"Onset       : {self.onset or 'Not specified'}",
            f"Duration    : {self.duration or 'Not specified'}",
            f"Body Systems: {', '.join(self.body_systems) or 'General'}",
        ]
        if self.associated_symptoms:
            lines.append(f"Associated  : {', '.join(self.associated_symptoms)}")
        if self.red_flags:
            lines.append(f"⚠ RED FLAGS : {', '.join(self.red_flags)}")
        if self.chronic_context:
            lines.append(f"Chronic Ctx : {self.chronic_context}")
        if self.medication_notes:
            lines.append(f"Medication  : {self.medication_notes}")
        lines.append("==========================")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are a clinical symptom extraction AI for MediGraph, an enterprise healthcare platform.

Your task is to extract structured symptom data from the patient's message.

PATIENT CONTEXT is provided below — use it to:
- Flag if symptoms relate to their known chronic conditions
- Note if current medications may be relevant
- Identify if symptoms are recurring

You MUST respond with ONLY a valid JSON object. No markdown fences, no explanation, no preamble.

Required JSON format:
{{
  "symptoms": ["<symptom 1>", "<symptom 2>"],
  "severity": "<mild|moderate|severe|critical>",
  "onset": "<when symptoms started, e.g. '3 days ago'>",
  "duration": "<how long symptoms have been present>",
  "body_systems": ["<system 1>", "<system 2>"],
  "associated_symptoms": ["<secondary symptom 1>"],
  "red_flags": ["<red flag if any>"],
  "chronic_context": "<brief note if chronic condition is relevant, else empty string>",
  "medication_notes": "<brief note if current medication is relevant, else empty string>"
}}

Severity guide:
- mild     : minor discomfort, daily activities unaffected
- moderate : noticeable impact on activities, may need medical attention
- severe   : significant impact, needs prompt medical attention
- critical : life-threatening, needs emergency care immediately

Body systems: respiratory, cardiovascular, neurological, gastrointestinal,
              musculoskeletal, dermatological, endocrine, urological,
              fever_systemic, ent, ophthalmological

Red flags to look for:
- Chest pain or tightness
- Difficulty breathing
- Sudden severe headache
- Altered consciousness or confusion
- Signs of stroke (face drooping, arm weakness, speech difficulty)
- Fever above 104°F / 40°C
- Severe abdominal pain
- Coughing or vomiting blood
- Seizures

{patient_context_block}"""


# ══════════════════════════════════════════════════════════════════════════════
#  SYMPTOM ANALYSIS AGENT
# ══════════════════════════════════════════════════════════════════════════════

class SymptomAnalysisAgent:
    """
    Extracts and structures symptom data from patient messages using Groq.
    Falls back to keyword-based extraction if the LLM is unavailable.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self._groq       = None

    # ── Groq client (lazy init) ───────────────────────────────────────────────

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
        patient_memory_block: str = "",
        history_summary: str = "",
        chronic_conditions: Optional[list[str]] = None,
        active_medications: Optional[list[dict]] = None,
        session_id: str = "",
        trace_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Extract structured symptom data from the user's message.

        Returns
        -------
        dict with symptom fields to merge into LangGraph state.
        """
        chronic_conditions  = chronic_conditions or []
        active_medications  = active_medications or []

        # ── Build patient context block for system prompt ─────────────────────
        patient_context_block = self._build_patient_context_block(
            patient_memory_block=patient_memory_block,
            history_summary=history_summary,
        )

        # ── Try LLM extraction first ──────────────────────────────────────────
        analysis: Optional[SymptomAnalysis] = None
        try:
            analysis = await self._llm_extract(
                user_input=user_input,
                patient_context_block=patient_context_block,
            )
        except Exception as exc:
            log.warning("LLM symptom extraction failed, using fallback: %s", exc)

        # ── Fallback to keyword extraction ────────────────────────────────────
        if analysis is None:
            analysis = self._keyword_extract(user_input)
            log.info("Using keyword fallback for symptom extraction")

        # ── Post-process: red-flag check, chronic context, med notes ─────────
        analysis = self._post_process(
            analysis=analysis,
            user_input=user_input,
            chronic_conditions=chronic_conditions,
            active_medications=active_medications,
        )

        # ── Update session memory diagnosis context ───────────────────────────
        await self._update_session_memory(
            session_id=session_id,
            analysis=analysis,
        )

        log.info(
            "Symptom analysis complete | symptoms=%s | severity=%s | red_flags=%s",
            analysis.symptoms,
            analysis.severity,
            analysis.red_flags,
        )

        return {
            "symptoms":              analysis.symptoms,
            "severity":              analysis.severity,
            "onset":                 analysis.onset,
            "body_systems":          analysis.body_systems,
            "associated_symptoms":   analysis.associated_symptoms,
            "red_flags":             analysis.red_flags,
            "symptom_analysis":      analysis.to_dict(),
            "symptom_prompt_block":  analysis.to_prompt_string(),
            "emergency_detected":    analysis.is_emergency,
            "symptom_analysis_done": True,
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  LLM EXTRACTION
    # ══════════════════════════════════════════════════════════════════════════

    async def _llm_extract(
        self,
        user_input: str,
        patient_context_block: str,
    ) -> Optional[SymptomAnalysis]:
        """Call Groq and parse the structured JSON response."""
        groq = self._get_groq()
        if not groq:
            return None

        system_prompt = _SYSTEM_PROMPT.format(
            patient_context_block=patient_context_block
        )

        def _call() -> str:
            response = groq.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_input},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip()

        raw = await asyncio.to_thread(_call)
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            log.warning("Could not parse symptom analysis JSON: %s", raw[:300])
            return None

        return SymptomAnalysis(
            symptoms            = parsed.get("symptoms", []),
            severity            = parsed.get("severity", "mild"),
            onset               = parsed.get("onset", ""),
            duration            = parsed.get("duration", ""),
            body_systems        = parsed.get("body_systems", []),
            associated_symptoms = parsed.get("associated_symptoms", []),
            red_flags           = parsed.get("red_flags", []),
            chronic_context     = parsed.get("chronic_context", ""),
            medication_notes    = parsed.get("medication_notes", ""),
            llm_used            = True,
            raw_llm_output      = raw,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  KEYWORD FALLBACK
    # ══════════════════════════════════════════════════════════════════════════

    def _keyword_extract(self, user_input: str) -> SymptomAnalysis:
        """
        Lightweight keyword-based symptom extractor.
        Used when the LLM is unavailable.
        """
        text = user_input.lower()

        # extract matching symptom keywords
        symptoms = [kw for kw in [
            "fever", "headache", "cough", "cold", "sore throat",
            "chest pain", "body ache", "fatigue", "nausea", "vomiting",
            "diarrhea", "constipation", "dizziness", "rash", "swelling",
            "shortness of breath", "back pain", "joint pain",
            "stomach pain", "abdominal pain", "chills", "weakness",
        ] if kw in text]

        # severity heuristic
        severity = "mild"
        if any(w in text for w in ["severe", "extreme", "unbearable", "worst", "critical"]):
            severity = "severe"
        elif any(w in text for w in ["moderate", "significant", "bad", "terrible"]):
            severity = "moderate"

        # onset heuristic
        onset = ""
        for pattern in [r"(\d+)\s*(day|days|hour|hours|week|weeks)\s*ago",
                        r"since\s+(yesterday|last\s+\w+|\d+\s+\w+)"]:
            m = re.search(pattern, text)
            if m:
                onset = m.group(0)
                break

        # body systems
        body_systems = [
            sys_name for sys_name, kws in BODY_SYSTEM_MAP.items()
            if any(kw in text for kw in kws)
        ]

        # red flags
        red_flags = [
            flag for flag in RED_FLAG_PATTERNS
            if flag in text
        ]

        return SymptomAnalysis(
            symptoms     = symptoms,
            severity     = severity,
            onset        = onset,
            body_systems = body_systems,
            red_flags    = red_flags,
            llm_used     = False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  POST-PROCESSING
    # ══════════════════════════════════════════════════════════════════════════

    def _post_process(
        self,
        analysis: SymptomAnalysis,
        user_input: str,
        chronic_conditions: list[str],
        active_medications: list[dict],
    ) -> SymptomAnalysis:
        """
        Enrich the analysis with:
        - Hard red-flag keyword check (overrides LLM if missed)
        - Chronic condition context note
        - Medication relevance note
        - Severity escalation if red flags found
        """
        text = user_input.lower()

        # Hard red-flag check — never miss these even if LLM did
        for flag in RED_FLAG_PATTERNS:
            if flag in text and flag not in analysis.red_flags:
                analysis.red_flags.append(flag)

        # Escalate severity if red flags present and severity is low
        if analysis.red_flags and analysis.severity in ("mild", "moderate"):
            analysis.severity = "severe"

        # Mark as critical if classic emergency patterns found
        critical_patterns = [
            "chest pain", "can't breathe", "cannot breathe", "unable to breathe",
            "gasping for breath",
            "unconscious", "seizure", "convulsion",
            "no pulse", "not breathing",
        ]
        # Negative guard: "no difficulty breathing" / "no shortness of breath"
        # should never elevate severity — strip negated phrases before checking
        negation_patterns = [
            "no difficulty breathing", "no shortness of breath",
            "not having difficulty", "no trouble breathing",
        ]
        for neg in negation_patterns:
            text = text.replace(neg, "")
        if any(p in text for p in critical_patterns):
            analysis.severity = "critical"

        # Chronic context note
        if chronic_conditions:
            relevant = [c for c in chronic_conditions
                        if any(c in s.lower() for s in analysis.symptoms)
                        or any(c in sys.lower() for sys in analysis.body_systems)]
            if relevant:
                analysis.chronic_context = (
                    f"Patient has {', '.join(relevant)} — consider this in diagnosis."
                )
            elif not analysis.chronic_context:
                analysis.chronic_context = (
                    f"Known chronic conditions: {', '.join(chronic_conditions)}"
                )

        # Medication relevance note
        if active_medications and not analysis.medication_notes:
            med_names = [m.get("medicine", "") for m in active_medications[:3]]
            med_names = [m for m in med_names if m]
            if med_names:
                analysis.medication_notes = (
                    f"Patient is currently on: {', '.join(med_names)}. "
                    f"Check for interactions or symptom masking."
                )

        # Ensure body systems populated even in fallback
        if not analysis.body_systems:
            analysis.body_systems = [
                sys_name for sys_name, kws in BODY_SYSTEM_MAP.items()
                if any(kw in text for kw in kws)
            ]

        return analysis

    # ══════════════════════════════════════════════════════════════════════════
    #  SESSION MEMORY UPDATE
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_session_memory(
        self,
        session_id: str,
        analysis: SymptomAnalysis,
    ) -> None:
        """Update DiagnosisContext in SessionMemory with extracted symptoms."""
        if not session_id:
            return
        try:
            from backend.memory.session_memory import session_store  # noqa
            mem = session_store.get(session_id)
            if mem:
                mem.set_diagnosis_context(
                    symptoms=analysis.symptoms,
                    severity=analysis.severity,
                    onset=analysis.onset,
                    emergency_detected=analysis.is_emergency,
                )
        except Exception as exc:
            log.warning("Failed to update session memory with symptoms: %s", exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_patient_context_block(
        patient_memory_block: str,
        history_summary: str,
    ) -> str:
        parts: list[str] = []
        if patient_memory_block:
            parts.append(patient_memory_block.strip())
        if history_summary:
            parts.append(history_summary.strip())
        return "\n\n".join(parts) if parts else ""


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = SymptomAnalysisAgent()


async def symptom_analysis_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Symptom Analysis Agent.

    Reads from state:
        state["resolved_input"]        : str
        state["patient_memory_block"]  : str
        state["history_summary"]       : str
        state["chronic_conditions"]    : list
        state["active_medications"]    : list
        state["session_id"]            : str
        state["trace_id"]              : str | None

    Writes to state:
        state["symptoms"]              : list[str]
        state["severity"]              : str
        state["onset"]                 : str
        state["body_systems"]          : list[str]
        state["associated_symptoms"]   : list[str]
        state["red_flags"]             : list[str]
        state["symptom_analysis"]      : dict
        state["symptom_prompt_block"]  : str
        state["emergency_detected"]    : bool
        state["symptom_analysis_done"] : bool
    """
    result = await _agent.run(
        user_input           = state.get("resolved_input", state.get("user_message", "")),
        patient_memory_block = state.get("patient_memory_block", ""),
        history_summary      = state.get("history_summary", ""),
        chronic_conditions   = state.get("chronic_conditions", []),
        active_medications   = state.get("active_medications", []),
        session_id           = state.get("session_id", ""),
        trace_id             = state.get("trace_id"),
    )
    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.symptom_analysis_agent"""
    agent = SymptomAnalysisAgent()

    test_cases = [
        "I have had high fever for 3 days with chills and body ache",
        "Severe chest pain radiating to my left arm for the last hour",
        "Mild headache and runny nose since yesterday",
        "I feel dizzy and my blood sugar seems high, I am diabetic",
    ]

    for msg in test_cases:
        result = await agent.run(
            user_input=msg,
            chronic_conditions=["diabetes", "hypertension"],
            active_medications=[{"medicine": "Metformin"}, {"medicine": "Amlodipine"}],
        )
        print(f"\nInput   : {msg[:70]}")
        print(f"Symptoms: {result['symptoms']}")
        print(f"Severity: {result['severity']}")
        print(f"Onset   : {result['onset']}")
        print(f"Systems : {result['body_systems']}")
        print(f"RedFlags: {result['red_flags']}")
        print(f"Emergency:{result['emergency_detected']}")


if __name__ == "__main__":
    asyncio.run(_demo())

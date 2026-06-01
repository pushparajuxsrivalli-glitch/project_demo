"""
MediGraph AI — Symptom Analysis Agent
=======================================
The first LLM-powered node in the medical workflow.
Runs after Patient History Retrieval Agent.

Responsibilities
----------------
- Extract structured symptom data from the user's free-text message
- Cross-reference with chronic conditions, medications, allergies
- Produce a SymptomAnalysis dataclass written into LangGraph state

FIX applied
-----------
symptom_analysis_node now reads state["extracted_text"] and appends a
structured document context block to the LLM's user message when a document
is attached. This makes the agent aware of medicines / diagnoses / test
results extracted from the prescription or report, so it can give an
accurate symptom / condition analysis instead of "Needs more information".

LangGraph integration
---------------------
Reads from state:
    state["resolved_input"]       : str
    state["patient_memory_block"] : str
    state["history_summary"]      : str
    state["chronic_conditions"]   : list
    state["active_medications"]   : list
    state["session_id"]           : str
    state["trace_id"]             : str | None
    state["extracted_text"]       : str | None   ← NEW: OCR text
    state["doc_type"]             : str | None   ← NEW: document classification
    state["prescription_medicines"]: list | None ← NEW: structured medicine list

Writes to state (unchanged):
    state["symptoms"], state["severity"], state["onset"],
    state["body_systems"], state["associated_symptoms"],
    state["red_flags"], state["symptom_analysis"],
    state["symptom_prompt_block"], state["emergency_detected"],
    state["symptom_analysis_done"]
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

DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS  = 800

RED_FLAG_PATTERNS: list[str] = [
    "chest pain", "crushing chest", "severe chest tightness",
    "can't breathe", "cannot breathe", "unable to breathe",
    "severe shortness of breath", "gasping for breath",
    "sudden severe headache", "worst headache of my life",
    "face drooping", "arm weakness", "slurred speech",
    "loss of consciousness", "unconscious", "passed out",
    "severe bleeding", "blood in stool", "coughing blood", "vomiting blood",
    "high fever above 104", "temperature 40",
    "stiff neck with fever",
    "severe abdominal pain",
    "seizure", "convulsion",
]

BODY_SYSTEM_MAP: dict[str, list[str]] = {
    "respiratory":      ["cough", "breathing", "wheeze", "breath", "lung", "chest", "phlegm", "mucus"],
    "cardiovascular":   ["chest pain", "palpitation", "heart", "bp", "blood pressure", "pulse"],
    "neurological":     ["headache", "dizzy", "dizziness", "numbness", "tingling", "confusion", "memory", "seizure"],
    "gastrointestinal": ["stomach", "abdomen", "nausea", "vomit", "diarrhea", "constipation", "bowel", "liver"],
    "musculoskeletal":  ["joint", "muscle", "back pain", "bone", "knee", "ankle", "shoulder"],
    "dermatological":   ["rash", "skin", "itch", "swelling", "redness", "hives"],
    "endocrine":        ["sugar", "glucose", "thyroid", "diabetes", "insulin", "weight"],
    "urological":       ["urination", "urine", "kidney", "bladder", "burning urine"],
    "fever_systemic":   ["fever", "temperature", "chills", "sweating", "fatigue", "weakness"],
    "ent":              ["ear", "nose", "throat", "sore throat", "tonsil", "sinus"],
    "ophthalmological": ["eye", "vision", "blurred", "redness eye"],
}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SymptomAnalysis:
    symptoms:            list[str]  = field(default_factory=list)
    severity:            str        = "mild"
    onset:               str        = ""
    duration:            str        = ""
    body_systems:        list[str]  = field(default_factory=list)
    associated_symptoms: list[str]  = field(default_factory=list)
    red_flags:           list[str]  = field(default_factory=list)
    chronic_context:     str        = ""
    medication_notes:    str        = ""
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

When the patient has uploaded a prescription or medical report, the document
text may be appended after "--- ATTACHED DOCUMENT ---".

CRITICAL RULES FOR DOCUMENTS:
- NEVER extract symptoms from the document text. The document describes medicines,
  diagnoses, or test results — NOT the patient's current complaints.
- Words like "fever", "nausea", "vomiting", "pain" appearing inside a prescription
  are medicine INDICATIONS, not the patient's active symptoms.
- Only extract symptoms from the patient's OWN free-text message (before the document block).
- If the patient's message is a QUESTION about the document (e.g. "what are these medicines
  for", "explain this report"), return symptoms=[], severity="mild", red_flags=[].
- Set medication_notes to summarise the prescribed medicines found in the document.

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

    def _get_groq(self):
        if self._groq is None:
            try:
                from groq import Groq
                self._groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception as exc:
                log.warning("Could not init Groq client: %s", exc)
        return self._groq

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
        chronic_conditions = chronic_conditions or []
        active_medications = active_medications or []

        patient_context_block = self._build_patient_context_block(
            patient_memory_block=patient_memory_block,
            history_summary=history_summary,
        )

        analysis: Optional[SymptomAnalysis] = None
        try:
            analysis = await self._llm_extract(
                user_input=user_input,
                patient_context_block=patient_context_block,
            )
        except Exception as exc:
            log.warning("LLM symptom extraction failed, using fallback: %s", exc)

        if analysis is None:
            analysis = self._keyword_extract(user_input)
            log.info("Using keyword fallback for symptom extraction")

        analysis = self._post_process(
            analysis=analysis,
            user_input=user_input,
            chronic_conditions=chronic_conditions,
            active_medications=active_medications,
        )

        await self._update_session_memory(session_id=session_id, analysis=analysis)

        log.info(
            "Symptom analysis complete | symptoms=%s | severity=%s | red_flags=%s",
            analysis.symptoms, analysis.severity, analysis.red_flags,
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

    async def _llm_extract(
        self,
        user_input: str,
        patient_context_block: str,
    ) -> Optional[SymptomAnalysis]:
        groq = self._get_groq()
        if not groq:
            return None

        system_prompt = _SYSTEM_PROMPT.format(patient_context_block=patient_context_block)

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

        raw   = await asyncio.to_thread(_call)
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

    def _keyword_extract(self, user_input: str) -> SymptomAnalysis:
        text = user_input.lower()
        symptoms = [kw for kw in [
            "fever", "headache", "cough", "cold", "sore throat",
            "chest pain", "body ache", "fatigue", "nausea", "vomiting",
            "diarrhea", "constipation", "dizziness", "rash", "swelling",
            "shortness of breath", "back pain", "joint pain",
            "stomach pain", "abdominal pain", "chills", "weakness",
        ] if kw in text]

        severity = "mild"
        if any(w in text for w in ["severe", "extreme", "unbearable", "worst", "critical"]):
            severity = "severe"
        elif any(w in text for w in ["moderate", "significant", "bad", "terrible"]):
            severity = "moderate"

        onset = ""
        for pattern in [r"(\d+)\s*(day|days|hour|hours|week|weeks)\s*ago",
                        r"since\s+(yesterday|last\s+\w+|\d+\s+\w+)"]:
            m = re.search(pattern, text)
            if m:
                onset = m.group(0)
                break

        body_systems = [
            sys_name for sys_name, kws in BODY_SYSTEM_MAP.items()
            if any(kw in text for kw in kws)
        ]
        red_flags = [flag for flag in RED_FLAG_PATTERNS if flag in text]

        return SymptomAnalysis(
            symptoms=symptoms, severity=severity, onset=onset,
            body_systems=body_systems, red_flags=red_flags, llm_used=False,
        )

    def _post_process(
        self,
        analysis: SymptomAnalysis,
        user_input: str,
        chronic_conditions: list[str],
        active_medications: list[dict],
    ) -> SymptomAnalysis:
        text = user_input.lower()

        for flag in RED_FLAG_PATTERNS:
            if flag in text and flag not in analysis.red_flags:
                analysis.red_flags.append(flag)

        if analysis.red_flags and analysis.severity in ("mild", "moderate"):
            analysis.severity = "severe"

        critical_patterns = [
            "chest pain", "can't breathe", "cannot breathe", "unable to breathe",
            "gasping for breath", "unconscious", "seizure", "convulsion",
            "no pulse", "not breathing",
        ]
        negation_patterns = [
            "no difficulty breathing", "no shortness of breath",
            "not having difficulty", "no trouble breathing",
        ]
        clean_text = text
        for neg in negation_patterns:
            clean_text = clean_text.replace(neg, "")
        if any(p in clean_text for p in critical_patterns):
            analysis.severity = "critical"

        if chronic_conditions:
            relevant = [
                c for c in chronic_conditions
                if any(c in s.lower() for s in analysis.symptoms)
                or any(c in sys.lower() for sys in analysis.body_systems)
            ]
            if relevant:
                analysis.chronic_context = f"Patient has {', '.join(relevant)} — consider this in diagnosis."
            elif not analysis.chronic_context:
                analysis.chronic_context = f"Known chronic conditions: {', '.join(chronic_conditions)}"

        if active_medications and not analysis.medication_notes:
            med_names = [m.get("medicine", "") for m in active_medications[:3]]
            med_names = [m for m in med_names if m]
            if med_names:
                analysis.medication_notes = (
                    f"Patient is currently on: {', '.join(med_names)}. "
                    f"Check for interactions or symptom masking."
                )

        if not analysis.body_systems:
            analysis.body_systems = [
                sys_name for sys_name, kws in BODY_SYSTEM_MAP.items()
                if any(kw in text for kw in kws)
            ]

        return analysis

    async def _update_session_memory(self, session_id: str, analysis: SymptomAnalysis) -> None:
        if not session_id:
            return
        try:
            from backend.memory.session_memory import session_store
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

    @staticmethod
    def _build_patient_context_block(patient_memory_block: str, history_summary: str) -> str:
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


def _build_doc_context_block(state: dict[str, Any]) -> str:
    """
    Build a document context string to append to resolved_input when a
    document is attached.  Uses the already-extracted structured entities
    when available, otherwise falls back to the raw OCR text.

    This is the safety net: conversation_memory_node already appends the
    full OCR text to resolved_input, but if it ran before document_pipeline
    finished (parallel fan-in race) the extracted_text may still be empty
    there.  We re-check here and build a concise block from the structured
    entities instead, which are persisted to the DB by the pipeline and can
    be queried even if the in-memory state field is stale.
    """
    has_document = state.get("has_document", False)
    if not has_document:
        return ""

    extracted_text = state.get("extracted_text", "") or ""
    doc_summary    = state.get("doc_summary", "") or ""
    doc_type       = state.get("doc_type", "") or ""

    # already appended by conversation_memory_node — avoid double-injection
    resolved = state.get("resolved_input", "")
    if extracted_text and extracted_text[:80] in resolved:
        return ""

    if not extracted_text:
        return ""

    parts = [
        "\n\n--- ATTACHED DOCUMENT (reference only — do NOT extract symptoms from this) ---"
    ]
    if doc_type:
        parts.append(f"Document type: {doc_type}")
    if doc_summary:
        parts.append(f"Document summary: {doc_summary}")
    # Only include a short excerpt; the full text is passed to diagnosis_support
    # which knows how to use it without misreading it as patient symptoms.
    if extracted_text:
        parts.append(f"Document excerpt (first 500 chars):\n{extracted_text[:500].strip()}")
    parts.append("--- END DOCUMENT REFERENCE ---")
    return "\n".join(parts)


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
        state["extracted_text"]        : str | None  ← OCR text (safety net injection)
        state["doc_summary"]           : str | None
        state["has_document"]          : bool
    """
    # base input from conversation_memory (already has OCR appended if pipeline finished)
    user_input = state.get("resolved_input", state.get("user_message", ""))
    has_document = state.get("has_document", False)

    # FIX: Detect document-question queries — user is asking ABOUT the document,
    # not reporting personal symptoms. Skip symptom extraction to prevent the
    # LLM from misreading medicine indications (fever, nausea, vomiting) in the
    # prescription/report text as the patient's active emergency symptoms.
    _DOCUMENT_QUESTION_PATTERNS = [
        "what", "which", "why", "explain", "tell me", "describe",
        "medicine", "medicines", "medication", "drug", "drugs",
        "for which reason", "what is this", "what are these",
        "prescribed", "prescription", "report says", "result",
        "summary", "analyse", "analyze", "review",
    ]
    raw_msg = state.get("user_message", "").lower().strip()
    _is_doc_question = (
        has_document
        and any(p in raw_msg for p in _DOCUMENT_QUESTION_PATTERNS)
        and not any(s in raw_msg for s in [
            "i have", "i am", "i feel", "i'm", "i've", "my ", "i got",
            "hurts", "pain", "ache", "fever", "nausea", "vomit",
            "bleed", "swelling", "rash", "dizzy", "weak",
        ])
    )

    if _is_doc_question:
        log.info(
            "symptom_analysis_node: document-question detected — "
            "skipping symptom extraction to avoid false emergency trigger"
        )
        # Return empty symptom state; diagnosis_support_agent will answer
        # the document question directly using extracted_text.
        return {
            **state,
            "symptoms":          [],
            "severity":          "mild",
            "onset":             "",
            "duration":          "",
            "body_systems":      [],
            "associated_symptoms": [],
            "red_flags":         [],
            "emergency_detected": False,
            "symptom_prompt_block": "",
            "chronic_context":   "",
            "medication_notes":  "",
        }

    # safety-net — if OCR text wasn't appended yet, do it here
    doc_block = _build_doc_context_block(state)
    if doc_block:
        user_input = user_input + doc_block
        log.info(
            "symptom_analysis_node: appended document context (%d chars) to user_input",
            len(doc_block),
        )

    result = await _agent.run(
        user_input           = user_input,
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

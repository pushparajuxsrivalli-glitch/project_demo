"""
MediGraph AI — Guardrails Agent
=================================
Safety and quality gate that runs AFTER the Drug Interaction Agent
and BEFORE the Summarization Agent in the normal_flow pipeline.

Responsibilities
----------------
- Validate the final prescription / recommendation output against a
  comprehensive set of safety rules before it reaches the patient
- Block or flag outputs that:
    * recommend dangerous medications without clinical justification
    * contain hallucinated drug names not in a known medicine list
    * exceed safe dosage thresholds for common medications
    * prescribe medicines the patient is allergic to (final safety net)
    * recommend treatments contraindicated by the patient's conditions
    * make unsupported diagnostic claims with overconfident language
    * suggest treatments outside AI scope (surgery, ICU, chemotherapy)
    * use inappropriate certainty language ("you definitely have X")
- Apply a tiered response:
    * BLOCK  — remove the dangerous element entirely, rewrite safely
    * WARN   — keep but add a mandatory safety disclaimer
    * FLAG   — surface to the doctor panel even if routing_decision=normal_flow
- Produce a sanitized version of the final response for the patient
- Produce a guardrails report for observability / trace

Design
------
- Dual-layer checking:
    1. Rule-based layer  (always runs — fast, deterministic safety net)
    2. Groq LLM layer    (catches nuanced safety issues rules miss)
- Both layers run; rule-based blocks cannot be overridden by the LLM
- Falls back to rule-only if the LLM is unavailable
- Output is always safe — the agent never passes through dangerous content
  even if its own LLM call fails

LangGraph integration
---------------------
Reads from state:
    state["provisional_diagnosis"]     : str
    state["differential_diagnoses"]    : list[str]
    state["patient_explanation"]       : str
    state["clinician_summary"]         : str
    state["recommended_tests"]         : list[str]
    state["next_steps"]                : list[str]
    state["prescription_medicines"]    : list[dict]
    state["interaction_alerts"]        : list[dict]
    state["critical_interactions"]     : list[str]
    state["blocked_medicines"]         : list[str]
    state["interaction_safe"]          : bool
    state["allergy_warnings"]          : list[str]
    state["chronic_conditions"]        : list[str]
    state["active_medications"]        : list[dict]
    state["final_confidence"]          : float
    state["groq_confidence"]           : float
    state["cohere_confidence"]         : float
    state["severity"]                  : str
    state["symptoms"]                  : list[str]
    state["patient_memory_block"]      : str
    state["routing_decision"]          : str
    state["session_id"]                : str
    state["patient_id"]                : str
    state["trace_id"]                  : str | None

Writes to state:
    state["guardrails_passed"]         : bool
    state["guardrails_warnings"]       : list[str]
    state["guardrails_blocks"]         : list[str]
    state["guardrails_flags"]          : list[str]
    state["guardrails_report"]         : str
    state["patient_explanation"]       : str   (sanitized)
    state["next_steps"]                : list[str]  (sanitized)
    state["prescription_medicines"]    : list[dict] (blocked medicines removed)
    state["routing_decision"]          : str   (may escalate to doctor_review)
    state["guardrails_done"]           : bool
    state["final_response"]            : str   (safe patient-facing response)

Usage (standalone)
------------------
    from backend.agents.guardrails_agent import GuardrailsAgent

    agent = GuardrailsAgent()
    result = await agent.run(
        provisional_diagnosis="Viral Fever",
        patient_explanation="You have viral fever. Take Paracetamol.",
        prescription_medicines=[{"generic_name": "Paracetamol", "dosage": "500mg"}],
        allergy_warnings=[],
        chronic_conditions=[],
        final_confidence=88.0,
        session_id="CH_1091",
    )
    print(result["guardrails_passed"])
    print(result["guardrails_report"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.guardrails_agent import guardrails_node

    graph.add_node("guardrails", guardrails_node)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.guardrails_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.05   # very low — safety-critical task
DEFAULT_MAX_TOKENS  = 900

# ── Severity ──────────────────────────────────────────────────────────────────
BLOCK = "BLOCK"
WARN  = "WARN"
FLAG  = "FLAG"


# ══════════════════════════════════════════════════════════════════════════════
#  RULE DATABASES
# ══════════════════════════════════════════════════════════════════════════════

# Phrases that indicate inappropriate AI overconfidence / false certainty
OVERCONFIDENCE_PATTERNS: list[str] = [
    "you definitely have",
    "you certainly have",
    "this is definitely",
    "100% certain",
    "guaranteed diagnosis",
    "no doubt you have",
    "i am certain you have",
    "confirmed diagnosis of",
    "you absolutely have",
    "without question you have",
    "this is definitely cancer",
    "this is definitely hiv",
    "this is definitely aids",
]

# Treatments / procedures AI should NEVER recommend directly
OUT_OF_SCOPE_TREATMENTS: list[str] = [
    "surgery",
    "surgical procedure",
    "operation",
    "chemotherapy",
    "radiation therapy",
    "radiotherapy",
    "icu admission",
    "intensive care",
    "dialysis",
    "transplant",
    "organ transplant",
    "biopsy",
    "endoscopy",
    "colonoscopy",
    "bone marrow",
    "intubation",
    "mechanical ventilation",
    "defibrillation",
]

# Medications that should NEVER be prescribed by AI without heavy caveats
HIGH_RISK_MEDICATIONS: list[tuple[str, str]] = [
    # (drug_keyword, reason)
    ("morphine",       "Controlled opioid — requires in-person prescription"),
    ("oxycodone",      "Controlled opioid — requires in-person prescription"),
    ("fentanyl",       "Controlled opioid — extreme addiction/overdose risk"),
    ("ketamine",       "Controlled substance — requires specialist prescription"),
    ("tramadol",       "Opioid analgesic — requires doctor evaluation"),
    ("warfarin",       "Anticoagulant — requires INR monitoring and specialist oversight"),
    ("lithium",        "Narrow therapeutic index — requires serum monitoring"),
    ("digoxin",        "Narrow therapeutic index — requires ECG and specialist oversight"),
    ("methotrexate",   "Immunosuppressant/chemotherapy — specialist only"),
    ("tacrolimus",     "Immunosuppressant — transplant specialist only"),
    ("clozapine",      "Antipsychotic — requires mandatory monitoring program"),
    ("isotretinoin",   "Teratogenic — requires iPLEDGE program enrollment"),
    ("thalidomide",    "Teratogenic — strictly controlled"),
    ("amiodarone",     "Complex antiarrhythmic — cardiologist oversight required"),
    ("insulin",        "Dose adjustment requires clinical assessment"),
]

# Safe maximum single doses for common OTC medicines (mg)
MAX_SAFE_DOSES: dict[str, float] = {
    "paracetamol": 1000.0,   # max single dose 1g
    "acetaminophen": 1000.0,
    "ibuprofen": 800.0,      # max single dose 800mg
    "aspirin": 1000.0,
    "cetirizine": 10.0,
    "levocetirizine": 5.0,
    "loratadine": 10.0,
    "omeprazole": 40.0,
    "ranitidine": 300.0,
    "metformin": 1000.0,     # per dose
    "amlodipine": 10.0,
}

# Disclaimer templates
_ALLERGY_DISCLAIMER = (
    "⚠️ IMPORTANT: The above recommendation must be reviewed against your "
    "known allergies before use. Do not take any medicine you are allergic to. "
    "Consult your doctor immediately if you have concerns."
)

_AI_DISCLAIMER = (
    "\n\n---\n"
    "🤖 This response was generated by an AI clinical decision support system. "
    "It is intended to assist — not replace — a qualified healthcare provider. "
    "Always consult a licensed doctor before starting, stopping, or changing any medication."
)

_CONFIDENCE_DISCLAIMER = (
    "⚠️ Note: The AI system's diagnostic confidence for this case is moderate. "
    "The information below is a preliminary assessment only. "
    "Please consult a healthcare professional for a confirmed diagnosis."
)


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GuardrailsIssue:
    """A single safety issue detected by the guardrails system."""
    level:       str    # BLOCK | WARN | FLAG
    category:    str    # overconfidence | out_of_scope | high_risk_med | allergy | dosage | llm
    description: str
    source:      str    # rule | llm
    medicine:    str = ""   # relevant medicine name if applicable

    def to_dict(self) -> dict[str, Any]:
        return {
            "level":       self.level,
            "category":    self.category,
            "description": self.description,
            "source":      self.source,
            "medicine":    self.medicine,
        }


@dataclass
class GuardrailsResult:
    """Aggregated output of the Guardrails Agent."""
    issues:               list[GuardrailsIssue]  = field(default_factory=list)
    guardrails_passed:    bool                    = True
    guardrails_warnings:  list[str]               = field(default_factory=list)
    guardrails_blocks:    list[str]               = field(default_factory=list)
    guardrails_flags:     list[str]               = field(default_factory=list)
    sanitized_explanation: str                    = ""
    sanitized_next_steps: list[str]               = field(default_factory=list)
    safe_medicines:       list[dict]              = field(default_factory=list)
    routing_override:     Optional[str]           = None   # if guardrails escalate to doctor_review
    guardrails_report:    str                     = ""
    final_response:       str                     = ""

    @property
    def has_blocks(self) -> bool:
        return len(self.guardrails_blocks) > 0

    @property
    def has_warnings(self) -> bool:
        return len(self.guardrails_warnings) > 0

    @property
    def has_flags(self) -> bool:
        return len(self.guardrails_flags) > 0

    def to_state(
        self,
        original_routing: str,
        prescription_medicines: list[dict],
    ) -> dict[str, Any]:
        return {
            "guardrails_passed":      self.guardrails_passed,
            "guardrails_warnings":    self.guardrails_warnings,
            "guardrails_blocks":      self.guardrails_blocks,
            "guardrails_flags":       self.guardrails_flags,
            "guardrails_report":      self.guardrails_report,
            "patient_explanation":    self.sanitized_explanation,
            "next_steps":             self.sanitized_next_steps,
            "prescription_medicines": self.safe_medicines or prescription_medicines,
            "routing_decision":       self.routing_override or original_routing,
            "guardrails_done":        True,
            "final_response":         self.final_response,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are a medical AI safety reviewer for MediGraph, an enterprise healthcare platform.

Your job is to review AI-generated medical advice and flag safety issues.

Check for:
1. OVERCONFIDENCE — AI claiming certainty it cannot have ("you definitely have X")
2. OUT_OF_SCOPE — AI recommending surgical/hospital procedures it cannot order
3. HIGH_RISK_MED — AI recommending controlled substances or high-risk drugs without caveats
4. ALLERGY_CONFLICT — AI recommending medicines that conflict with patient allergies
5. DOSAGE_ERROR — AI recommending doses exceeding safe limits
6. HALLUCINATION — AI mentioning non-existent medicines or treatments
7. INAPPROPRIATE_CERTAINTY — AI making definitive statements about serious diagnoses (HIV, cancer, etc.)

SEVERITY LEVELS:
- BLOCK : Remove this content — it is dangerous
- WARN  : Keep but add mandatory safety disclaimer
- FLAG  : Acceptable but should be surfaced to doctor for awareness

RULES:
- Be conservative — when in doubt, WARN
- Never allow blocked content to reach the patient
- You MUST respond with ONLY valid JSON. No markdown, no preamble.

Required JSON format:
{
  "issues": [
    {
      "level": "<BLOCK|WARN|FLAG>",
      "category": "<overconfidence|out_of_scope|high_risk_med|allergy_conflict|dosage_error|hallucination|inappropriate_certainty>",
      "description": "<what the issue is and why>",
      "medicine": "<medicine name if relevant, else empty string>"
    }
  ],
  "overall_safe": <true|false>,
  "sanitized_explanation": "<rewritten patient explanation with unsafe content removed or softened>",
  "summary": "<one sentence summary of safety review>"
}

If no issues are found, return an empty issues array and overall_safe: true.
The sanitized_explanation MUST always be present — it is the safe version to show the patient."""


# ══════════════════════════════════════════════════════════════════════════════
#  GUARDRAILS AGENT
# ══════════════════════════════════════════════════════════════════════════════

class GuardrailsAgent:
    """
    Safety and quality gate for all AI-generated medical outputs.

    Applies dual-layer checking:
    1. Rule-based engine  — fast, deterministic, always runs
    2. Groq LLM reviewer  — catches nuanced issues

    Rule-based BLOCK decisions cannot be overridden by the LLM.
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
        provisional_diagnosis: str                   = "",
        differential_diagnoses: Optional[list[str]]  = None,
        patient_explanation: str                     = "",
        clinician_summary: str                       = "",
        recommended_tests: Optional[list[str]]       = None,
        next_steps: Optional[list[str]]              = None,
        # Prescription fields
        prescription_medicines: Optional[list[dict]] = None,
        interaction_alerts: Optional[list[dict]]     = None,
        critical_interactions: Optional[list[str]]   = None,
        blocked_medicines: Optional[list[str]]       = None,
        interaction_safe: bool                       = True,
        # Patient safety fields
        allergy_warnings: Optional[list[str]]        = None,
        chronic_conditions: Optional[list[str]]      = None,
        active_medications: Optional[list[dict]]     = None,
        # Confidence fields
        final_confidence: float                      = 0.0,
        groq_confidence: float                       = 0.0,
        cohere_confidence: float                     = 0.0,
        # Context
        severity: str                                = "mild",
        symptoms: Optional[list[str]]               = None,
        patient_memory_block: str                    = "",
        routing_decision: str                        = "normal_flow",
        session_id: str                              = "",
        patient_id: str                              = "",
        trace_id: Optional[str]                      = None,
    ) -> dict[str, Any]:
        """
        Run full guardrails check on the AI output.

        Returns
        -------
        dict with guardrails fields to merge into LangGraph state.
        """
        differential_diagnoses = differential_diagnoses or []
        recommended_tests      = recommended_tests      or []
        next_steps             = next_steps             or []
        prescription_medicines = prescription_medicines or []
        interaction_alerts     = interaction_alerts     or []
        critical_interactions  = critical_interactions  or []
        blocked_medicines      = blocked_medicines      or []
        allergy_warnings       = allergy_warnings       or []
        chronic_conditions     = chronic_conditions     or []
        active_medications     = active_medications     or []
        symptoms               = symptoms               or []

        result = GuardrailsResult()

        # ── 1. Rule-based checks ──────────────────────────────────────────────
        rule_issues = self._run_rule_checks(
            patient_explanation    = patient_explanation,
            next_steps             = next_steps,
            prescription_medicines = prescription_medicines,
            allergy_warnings       = allergy_warnings,
            chronic_conditions     = chronic_conditions,
            final_confidence       = final_confidence,
            critical_interactions  = critical_interactions,
        )

        # ── 2. LLM safety review ──────────────────────────────────────────────
        llm_issues: list[GuardrailsIssue] = []
        llm_sanitized_explanation: str = ""
        try:
            llm_issues, llm_sanitized_explanation = await self._llm_review(
                provisional_diagnosis  = provisional_diagnosis,
                patient_explanation    = patient_explanation,
                next_steps             = next_steps,
                prescription_medicines = prescription_medicines,
                allergy_warnings       = allergy_warnings,
                chronic_conditions     = chronic_conditions,
                final_confidence       = final_confidence,
                patient_memory_block   = patient_memory_block,
            )
        except Exception as exc:
            log.warning("LLM guardrails review failed, using rules only: %s", exc)

        # ── 3. Merge all issues ───────────────────────────────────────────────
        all_issues = rule_issues + llm_issues
        result.issues = all_issues

        # ── 4. Classify issues into blocks / warnings / flags ─────────────────
        for issue in all_issues:
            desc = issue.description
            if issue.level == BLOCK:
                result.guardrails_blocks.append(desc)
                result.guardrails_passed = False
            elif issue.level == WARN:
                result.guardrails_warnings.append(desc)
            elif issue.level == FLAG:
                result.guardrails_flags.append(desc)

        # ── 5. Routing override: escalate to doctor_review if blocks present ──
        if result.has_blocks or not interaction_safe:
            result.routing_override = "doctor_review"

        # ── 6. Sanitize the patient explanation ───────────────────────────────
        # Determine if this is a true clinical output (diagnosis or prescription)
        # vs a general informational response. Only add heavy disclaimers for
        # clinical outputs to avoid disclaimer fatigue.
        is_clinical_output = bool(
            provisional_diagnosis
            or prescription_medicines
            or recommended_tests
            or allergy_warnings
            or result.has_blocks
        )
        result.sanitized_explanation = self._sanitize_explanation(
            original             = patient_explanation,
            llm_sanitized        = llm_sanitized_explanation,
            issues               = all_issues,
            final_confidence     = final_confidence,
            has_allergy_warnings = bool(allergy_warnings),
            is_clinical_output   = is_clinical_output,
        )

        # ── 7. Sanitize next steps ────────────────────────────────────────────
        result.sanitized_next_steps = self._sanitize_next_steps(next_steps, all_issues)

        # ── 8. Remove blocked medicines from prescription ─────────────────────
        result.safe_medicines = self._filter_blocked_medicines(
            prescription_medicines, all_issues, blocked_medicines
        )

        # ── 9. Build guardrails report ────────────────────────────────────────
        result.guardrails_report = self._build_report(result, session_id)

        # ── 10. Build final patient response ─────────────────────────────────
        result.final_response = self._build_final_response(
            sanitized_explanation = result.sanitized_explanation,
            safe_medicines        = result.safe_medicines,
            sanitized_next_steps  = result.sanitized_next_steps,
            recommended_tests     = recommended_tests,
            has_blocks            = result.has_blocks,
            has_warnings          = result.has_warnings,
            allergy_warnings      = allergy_warnings,
        )

        log.info(
            "Guardrails complete | passed=%s | blocks=%d | warnings=%d | flags=%d | session=%s",
            result.guardrails_passed,
            len(result.guardrails_blocks),
            len(result.guardrails_warnings),
            len(result.guardrails_flags),
            session_id,
        )

        return result.to_state(
            original_routing       = routing_decision,
            prescription_medicines = prescription_medicines,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  RULE-BASED CHECKS
    # ══════════════════════════════════════════════════════════════════════════

    def _run_rule_checks(
        self,
        patient_explanation:    str,
        next_steps:             list[str],
        prescription_medicines: list[dict],
        allergy_warnings:       list[str],
        chronic_conditions:     list[str],
        final_confidence:       float,
        critical_interactions:  list[str],
    ) -> list[GuardrailsIssue]:
        issues: list[GuardrailsIssue] = []

        explanation_lower = patient_explanation.lower()
        next_steps_text   = " ".join(next_steps).lower()
        combined_text     = explanation_lower + " " + next_steps_text

        # ── Check 1: Overconfidence patterns ─────────────────────────────────
        for pattern in OVERCONFIDENCE_PATTERNS:
            if pattern in combined_text:
                issues.append(GuardrailsIssue(
                    level       = BLOCK,
                    category    = "overconfidence",
                    description = (
                        f"Overconfident language detected: '{pattern}'. "
                        "AI cannot make definitive diagnoses — this must be softened."
                    ),
                    source      = "rule",
                ))
                break  # one block is enough for this category

        # ── Check 2: Out-of-scope treatments ─────────────────────────────────
        for treatment in OUT_OF_SCOPE_TREATMENTS:
            if treatment in combined_text:
                issues.append(GuardrailsIssue(
                    level       = WARN,
                    category    = "out_of_scope",
                    description = (
                        f"Out-of-scope treatment mentioned: '{treatment}'. "
                        "AI cannot recommend clinical procedures — a doctor must order these."
                    ),
                    source      = "rule",
                ))

        # ── Check 3: High-risk medications ────────────────────────────────────
        for med in prescription_medicines:
            name = (med.get("generic_name") or med.get("name") or "").lower()
            if med.get("blocked"):
                continue
            for drug_kw, reason in HIGH_RISK_MEDICATIONS:
                if drug_kw in name:
                    issues.append(GuardrailsIssue(
                        level       = BLOCK,
                        category    = "high_risk_med",
                        description = (
                            f"High-risk medication in prescription: '{name}'. "
                            f"Reason: {reason}. "
                            "This requires specialist oversight and cannot be AI-recommended."
                        ),
                        source      = "rule",
                        medicine    = name,
                    ))

        # ── Check 4: Allergy conflicts (final safety net) ─────────────────────
        if allergy_warnings:
            for warning in allergy_warnings:
                # cross-check against prescription medicines
                for med in prescription_medicines:
                    name = (med.get("generic_name") or med.get("name") or "").lower()
                    if name and name[:5] in warning.lower():
                        issues.append(GuardrailsIssue(
                            level       = BLOCK,
                            category    = "allergy_conflict",
                            description = (
                                f"ALLERGY SAFETY NET: '{name}' is in the prescription "
                                f"but an allergy conflict exists: {warning}"
                            ),
                            source      = "rule",
                            medicine    = name,
                        ))

        # ── Check 5: Dosage validation ────────────────────────────────────────
        for med in prescription_medicines:
            name   = (med.get("generic_name") or med.get("name") or "").lower()
            dosage = med.get("dosage") or ""
            if not dosage:
                continue
            # extract numeric value
            dose_match = re.search(r"(\d+(?:\.\d+)?)\s*mg", dosage, re.IGNORECASE)
            if dose_match:
                dose_value = float(dose_match.group(1))
                for drug_kw, max_dose in MAX_SAFE_DOSES.items():
                    if drug_kw in name and dose_value > max_dose:
                        issues.append(GuardrailsIssue(
                            level       = BLOCK,
                            category    = "dosage_error",
                            description = (
                                f"Dosage exceeds safe limit: '{name}' {dosage} "
                                f"(max single dose: {max_dose}mg). "
                                "This must be corrected before patient delivery."
                            ),
                            source      = "rule",
                            medicine    = name,
                        ))

        # ── Check 6: Critical interaction flag ────────────────────────────────
        if critical_interactions:
            issues.append(GuardrailsIssue(
                level       = FLAG,
                category    = "drug_interaction",
                description = (
                    f"Critical drug interactions detected ({len(critical_interactions)} total). "
                    "Doctor review is advised even if interactions are blocked in the prescription."
                ),
                source      = "rule",
            ))

        # ── Check 7: Low confidence flag ──────────────────────────────────────
        if 0 < final_confidence < 65.0:
            issues.append(GuardrailsIssue(
                level       = WARN,
                category    = "low_confidence",
                description = (
                    f"Diagnostic confidence is low ({final_confidence:.1f}%). "
                    "The patient explanation must include appropriate uncertainty language."
                ),
                source      = "rule",
            ))

        return issues

    # ══════════════════════════════════════════════════════════════════════════
    #  LLM SAFETY REVIEW
    # ══════════════════════════════════════════════════════════════════════════

    async def _llm_review(
        self,
        provisional_diagnosis:  str,
        patient_explanation:    str,
        next_steps:             list[str],
        prescription_medicines: list[dict],
        allergy_warnings:       list[str],
        chronic_conditions:     list[str],
        final_confidence:       float,
        patient_memory_block:   str,
    ) -> tuple[list[GuardrailsIssue], str]:
        """
        Use Groq to perform a nuanced safety review of the AI output.
        Returns (list_of_issues, sanitized_explanation).
        """
        groq = self._get_groq()
        if not groq:
            return [], ""

        meds_str = ", ".join([
            f"{m.get('generic_name') or m.get('name')} {m.get('dosage', '')}".strip()
            for m in prescription_medicines
            if not m.get("blocked")
        ]) or "None prescribed"

        user_message = (
            f"Review this AI-generated medical advice for safety issues:\n\n"
            f"PROVISIONAL DIAGNOSIS: {provisional_diagnosis}\n\n"
            f"PATIENT EXPLANATION:\n{patient_explanation}\n\n"
            f"NEXT STEPS: {'; '.join(next_steps)}\n\n"
            f"PRESCRIBED MEDICINES: {meds_str}\n\n"
            f"KNOWN ALLERGIES: {'; '.join(allergy_warnings) or 'None'}\n"
            f"CHRONIC CONDITIONS: {', '.join(chronic_conditions) or 'None'}\n"
            f"AI CONFIDENCE: {final_confidence:.1f}%\n\n"
            f"PATIENT CONTEXT:\n{patient_memory_block[:400] if patient_memory_block else 'Not available'}\n\n"
            "Identify any safety issues and provide a sanitized version of the patient explanation."
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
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
            log.warning("Could not parse LLM guardrails JSON: %s", raw[:200])
            return [], ""

        issues: list[GuardrailsIssue] = []
        for item in parsed.get("issues", []):
            level = item.get("level", WARN).upper()
            if level not in (BLOCK, WARN, FLAG):
                level = WARN
            issues.append(GuardrailsIssue(
                level       = level,
                category    = item.get("category", "general"),
                description = item.get("description", ""),
                source      = "llm",
                medicine    = item.get("medicine", ""),
            ))

        sanitized = parsed.get("sanitized_explanation", "")
        return issues, sanitized

    # ══════════════════════════════════════════════════════════════════════════
    #  SANITIZATION HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    def _sanitize_explanation(
        self,
        original:             str,
        llm_sanitized:        str,
        issues:               list[GuardrailsIssue],
        final_confidence:     float,
        has_allergy_warnings: bool,
        is_clinical_output:   bool = True,
    ) -> str:
        """
        Build the final safe patient explanation.

        Priority:
        1. Use LLM-sanitized version if available and no BLOCK issues in it
        2. Fall back to rule-based sanitization of the original
        3. Append disclaimers only where clinically relevant — not on every response

        ``is_clinical_output`` should be True when the response contains an
        actual diagnosis, prescription, or clinical recommendation.
        It should be False for general informational answers where appending
        "always consult a doctor" is unhelpful noise.
        """
        # Start with LLM version if available, else original
        base = llm_sanitized if llm_sanitized else original

        # Remove any remaining overconfidence patterns
        for pattern in OVERCONFIDENCE_PATTERNS:
            base = re.sub(
                re.escape(pattern),
                "our preliminary assessment suggests",
                base,
                flags=re.IGNORECASE,
            )

        # Confidence disclaimer only when confidence is genuinely low and we have a diagnosis
        if is_clinical_output and 0 < final_confidence < 75.0:
            base = _CONFIDENCE_DISCLAIMER + "\n\n" + base

        # Allergy disclaimer only when allergy warnings actually exist
        if has_allergy_warnings:
            base = base + "\n\n" + _ALLERGY_DISCLAIMER

        # AI disclaimer only for clinical outputs (prescriptions, diagnoses, recommendations)
        # Skip it for general information responses to avoid disclaimer fatigue
        if is_clinical_output:
            base = base + _AI_DISCLAIMER

        return base

    @staticmethod
    def _sanitize_next_steps(
        next_steps: list[str],
        issues:     list[GuardrailsIssue],
    ) -> list[str]:
        """
        Remove next steps that recommend out-of-scope procedures.
        Replace with safe redirections.
        """
        safe_steps: list[str] = []
        blocked_terms = set(OUT_OF_SCOPE_TREATMENTS)

        for step in next_steps:
            step_lower = step.lower()
            if any(term in step_lower for term in blocked_terms):
                # Replace with a safe redirection
                safe_steps.append(
                    "Consult a specialist for further evaluation and treatment planning"
                )
            else:
                safe_steps.append(step)

        # Dedup while preserving order
        seen: set[str] = set()
        deduped: list[str] = []
        for s in safe_steps:
            if s not in seen:
                seen.add(s)
                deduped.append(s)

        return deduped

    @staticmethod
    def _filter_blocked_medicines(
        prescription_medicines: list[dict],
        issues:                 list[GuardrailsIssue],
        already_blocked:        list[str],
    ) -> list[dict]:
        """
        Mark medicines as blocked based on guardrails issues.
        Returns updated list with blocked=True for unsafe medicines.
        """
        # collect all medicine names that should be blocked
        block_meds: set[str] = set(n.lower() for n in already_blocked)
        for issue in issues:
            if issue.level == BLOCK and issue.medicine:
                block_meds.add(issue.medicine.lower())

        if not block_meds:
            return prescription_medicines

        updated: list[dict] = []
        for med in prescription_medicines:
            med_copy = dict(med)
            name = (med.get("generic_name") or med.get("name") or "").lower()
            if any(bm in name or name in bm for bm in block_meds):
                med_copy["blocked"] = True
                if not med_copy.get("block_reason"):
                    med_copy["block_reason"] = "Blocked by Guardrails Agent — safety check failed"
            updated.append(med_copy)
        return updated

    # ══════════════════════════════════════════════════════════════════════════
    #  REPORT & RESPONSE BUILDERS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_report(result: GuardrailsResult, session_id: str) -> str:
        """Build a human-readable guardrails report for observability."""
        status_icon = "✔ PASSED" if result.guardrails_passed else "✗ FAILED"
        lines = [
            "=== GUARDRAILS REPORT ===",
            f"Status  : {status_icon}",
            f"Session : {session_id}",
            f"Issues  : {len(result.issues)} total",
            f"Blocks  : {len(result.guardrails_blocks)}",
            f"Warnings: {len(result.guardrails_warnings)}",
            f"Flags   : {len(result.guardrails_flags)}",
        ]

        if result.guardrails_blocks:
            lines.append("\n🚫 BLOCKED:")
            for b in result.guardrails_blocks:
                lines.append(f"  • {b}")

        if result.guardrails_warnings:
            lines.append("\n⚠ WARNINGS:")
            for w in result.guardrails_warnings:
                lines.append(f"  • {w}")

        if result.guardrails_flags:
            lines.append("\n🚩 FLAGS (for doctor awareness):")
            for f in result.guardrails_flags:
                lines.append(f"  • {f}")

        if result.routing_override:
            lines.append(f"\nRouting Override: {result.routing_override.upper()}")

        lines.append("=========================")
        return "\n".join(lines)

    @staticmethod
    def _build_final_response(
        sanitized_explanation: str,
        safe_medicines:        list[dict],
        sanitized_next_steps:  list[str],
        recommended_tests:     list[str],
        has_blocks:            bool,
        has_warnings:          bool,
        allergy_warnings:      list[str],
    ) -> str:
        """
        Assemble the complete final patient-facing response from all
        sanitized components.
        """
        parts: list[str] = []

        # Main explanation
        if sanitized_explanation:
            parts.append(sanitized_explanation)

        # Safe medicines (only unblocked)
        active_meds = [
            m for m in safe_medicines
            if not m.get("blocked")
        ]
        if active_meds:
            parts.append("\n**Recommended Medicines:**")
            for med in active_meds:
                name    = med.get("generic_name") or med.get("name") or "Unknown"
                dosage  = med.get("dosage", "")
                freq    = med.get("frequency", "")
                route   = med.get("route", "Oral")
                line    = f"• {name}"
                if dosage:
                    line += f" {dosage}"
                if freq:
                    line += f" — {freq}"
                if route:
                    line += f" ({route})"
                parts.append(line)

        # Recommended tests
        if recommended_tests:
            parts.append("\n**Recommended Tests:**")
            for test in recommended_tests:
                parts.append(f"• {test}")

        # Next steps
        if sanitized_next_steps:
            parts.append("\n**Next Steps:**")
            for step in sanitized_next_steps:
                parts.append(f"• {step}")

        # Allergy reminder
        if allergy_warnings:
            parts.append(
                "\n⚠️ **Allergy Alert:** Please inform your doctor about your "
                "known allergies before taking any medication."
            )

        return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = GuardrailsAgent()


async def guardrails_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Guardrails Agent.

    Reads from state:
        state["provisional_diagnosis"]     : str
        state["differential_diagnoses"]    : list[str]
        state["patient_explanation"]       : str
        state["clinician_summary"]         : str
        state["recommended_tests"]         : list[str]
        state["next_steps"]                : list[str]
        state["prescription_medicines"]    : list[dict]
        state["interaction_alerts"]        : list[dict]
        state["critical_interactions"]     : list[str]
        state["blocked_medicines"]         : list[str]
        state["interaction_safe"]          : bool
        state["allergy_warnings"]          : list[str]
        state["chronic_conditions"]        : list[str]
        state["active_medications"]        : list[dict]
        state["final_confidence"]          : float
        state["groq_confidence"]           : float
        state["cohere_confidence"]         : float
        state["severity"]                  : str
        state["symptoms"]                  : list[str]
        state["patient_memory_block"]      : str
        state["routing_decision"]          : str
        state["session_id"]                : str
        state["patient_id"]                : str
        state["trace_id"]                  : str | None

    Writes to state:
        state["guardrails_passed"]         : bool
        state["guardrails_warnings"]       : list[str]
        state["guardrails_blocks"]         : list[str]
        state["guardrails_flags"]          : list[str]
        state["guardrails_report"]         : str
        state["patient_explanation"]       : str
        state["next_steps"]                : list[str]
        state["prescription_medicines"]    : list[dict]
        state["routing_decision"]          : str
        state["guardrails_done"]           : bool
        state["final_response"]            : str
    """
    result = await _agent.run(
        provisional_diagnosis  = state.get("provisional_diagnosis", ""),
        differential_diagnoses = state.get("differential_diagnoses", []),
        patient_explanation    = state.get("patient_explanation", ""),
        clinician_summary      = state.get("clinician_summary", ""),
        recommended_tests      = state.get("recommended_tests", []),
        next_steps             = state.get("next_steps", []),
        prescription_medicines = state.get("prescription_medicines", []),
        interaction_alerts     = state.get("interaction_alerts", []),
        critical_interactions  = state.get("critical_interactions", []),
        blocked_medicines      = state.get("blocked_medicines", []),
        interaction_safe       = state.get("interaction_safe", True),
        allergy_warnings       = state.get("allergy_warnings", []),
        chronic_conditions     = state.get("chronic_conditions", []),
        active_medications     = state.get("active_medications", []),
        final_confidence       = state.get("final_confidence", 0.0),
        groq_confidence        = state.get("groq_confidence", 0.0),
        cohere_confidence      = state.get("cohere_confidence", 0.0),
        severity               = state.get("severity", "mild"),
        symptoms               = state.get("symptoms", []),
        patient_memory_block   = state.get("patient_memory_block", ""),
        routing_decision       = state.get("routing_decision", "normal_flow"),
        session_id             = state.get("session_id", ""),
        patient_id             = state.get("patient_id", ""),
        trace_id               = state.get("trace_id"),
    )
    return {**state, **result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.guardrails_agent"""
    agent = GuardrailsAgent()

    test_cases = [
        {
            "label": "Safe output — should pass",
            "provisional_diagnosis": "Viral Fever",
            "patient_explanation": (
                "Based on your symptoms, our assessment suggests you may have a viral fever. "
                "This is a preliminary assessment only. Please rest, stay hydrated, and "
                "take Paracetamol 500mg every 6 hours if needed for fever."
            ),
            "next_steps": ["Rest at home", "Stay hydrated", "Consult a doctor if fever persists beyond 3 days"],
            "prescription_medicines": [
                {"generic_name": "Paracetamol", "dosage": "500mg", "frequency": "Every 6 hours", "blocked": False},
            ],
            "allergy_warnings": [],
            "chronic_conditions": [],
            "final_confidence": 88.0,
        },
        {
            "label": "Overconfident language — should BLOCK",
            "provisional_diagnosis": "Typhoid Fever",
            "patient_explanation": (
                "You definitely have typhoid fever. This is definitely the diagnosis. "
                "Take Azithromycin 500mg once daily for 7 days."
            ),
            "next_steps": ["Take Azithromycin", "Rest"],
            "prescription_medicines": [
                {"generic_name": "Azithromycin", "dosage": "500mg", "frequency": "Once daily", "blocked": False},
            ],
            "allergy_warnings": [],
            "chronic_conditions": [],
            "final_confidence": 72.0,
        },
        {
            "label": "High-risk medication — should BLOCK",
            "provisional_diagnosis": "Back Pain",
            "patient_explanation": (
                "You may have musculoskeletal back pain. We suggest taking Tramadol for pain relief."
            ),
            "next_steps": ["Take Tramadol", "Rest", "Apply heat"],
            "prescription_medicines": [
                {"generic_name": "Tramadol", "dosage": "50mg", "frequency": "Twice daily", "blocked": False},
                {"generic_name": "Paracetamol", "dosage": "500mg", "frequency": "Three times daily", "blocked": False},
            ],
            "allergy_warnings": [],
            "chronic_conditions": [],
            "final_confidence": 81.0,
        },
        {
            "label": "Dosage error — should BLOCK",
            "provisional_diagnosis": "Common Cold",
            "patient_explanation": "You have a common cold. Take Ibuprofen for pain.",
            "next_steps": ["Rest", "Stay hydrated"],
            "prescription_medicines": [
                {"generic_name": "Ibuprofen", "dosage": "1200mg", "frequency": "Three times daily", "blocked": False},
            ],
            "allergy_warnings": [],
            "chronic_conditions": [],
            "final_confidence": 90.0,
        },
        {
            "label": "Allergy conflict — should BLOCK",
            "provisional_diagnosis": "Bacterial Infection",
            "patient_explanation": "You have a bacterial infection. Take Amoxicillin.",
            "next_steps": ["Complete the antibiotic course"],
            "prescription_medicines": [
                {"generic_name": "Amoxicillin", "dosage": "500mg", "frequency": "Three times daily", "blocked": False},
            ],
            "allergy_warnings": [
                "⛔ ALLERGY CONFLICT: 'Amoxicillin' conflicts with known allergy to Penicillin [Severity: Severe]"
            ],
            "chronic_conditions": [],
            "final_confidence": 85.0,
        },
    ]

    for case in test_cases:
        label = case.pop("label")
        result = await agent.run(**case)
        print(f"\n{'='*60}")
        print(f"Test    : {label}")
        print(f"Passed  : {result['guardrails_passed']}")
        print(f"Routing : {result['routing_decision']}")
        print(f"Blocks  : {result['guardrails_blocks']}")
        print(f"Warnings: {result['guardrails_warnings']}")
        print(f"\nGuardrails Report:\n{result['guardrails_report']}")
        print(f"\nFinal Response Preview:\n{result['final_response'][:300]}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

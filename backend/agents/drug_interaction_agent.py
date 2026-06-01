"""
MediGraph AI — Drug Interaction Agent
=======================================
Checks all recommended medicines (from the Prescription Recommendation Agent)
against:
  1. The patient's active medications       (from persistent memory / state)
  2. The patient's known allergies          (from persistent memory / state)
  3. Inter-drug interactions within the     (within the new prescription itself)
     new prescription
  4. Condition-specific contraindications   (e.g. beta-blockers in asthma,
     NSAIDs in renal failure, metformin in contrast procedures)

Position in workflow
--------------------
  Prescription Recommendation Agent
      → Drug Interaction Agent         ← YOU ARE HERE
      → Guardrails Agent
      → Summarization Agent

Responsibilities
----------------
- Parse all medicines from state["prescription_medicines"] (new Rx)
- Parse all active medications from state["active_medications"] (current Rx)
- Check every pair: (new medicine × active medicine) for interactions
- Check every pair: (new medicine × new medicine) for intra-prescription conflicts
- Check every new medicine against patient allergies
- Check every new medicine against patient's chronic conditions for
  contraindications
- Classify each interaction by severity:
    * CRITICAL  — potentially life-threatening, must block
    * MAJOR     — significant risk, flag for doctor review
    * MODERATE  — clinically significant, add warning note
    * MINOR     — minimal risk, informational note
- For CRITICAL interactions: mark the medicine as blocked + set
  routing_decision back to "doctor_review"
- For MAJOR interactions:   add a warning but do not block; flag for
  doctor attention
- Produce a structured interaction report for the Guardrails Agent
- Produce a patient-safe explanation of any warnings

Design
------
- Uses Groq (llama-3.3-70b-versatile) for interaction checking — LLMs have broad
  pharmacological knowledge that would be difficult to encode as rules
- Also applies a hard-coded rule layer for the most critical, common
  interactions (never rely solely on LLM for safety)
- Falls back to rule-based check only if LLM fails
- Output is strict JSON so Guardrails Agent can parse it programmatically

Hard-coded critical interaction rules (rule-based layer)
---------------------------------------------------------
These are ALWAYS checked regardless of LLM availability:

  MAOIs + SSRIs/SNRIs     → Serotonin Syndrome (CRITICAL)
  MAOIs + Tramadol        → Serotonin Syndrome (CRITICAL)
  Warfarin + NSAIDs       → Severe bleeding risk (CRITICAL)
  Warfarin + Aspirin      → Severe bleeding risk (CRITICAL)
  ACE inhibitors + ARBs   → Hyperkalemia, renal failure (CRITICAL)
  Metformin + IV contrast → Lactic acidosis risk (CRITICAL)
  Simvastatin + Clarithromycin → Rhabdomyolysis (CRITICAL)
  Fluoroquinolones + antacids  → Absorption blocked (MODERATE)
  NSAIDs + renal failure  → Acute kidney injury (CRITICAL - condition)
  Beta-blockers + asthma  → Bronchospasm (MAJOR - condition)
  Sulfonamides + sulfa allergy → Allergy cross-react (CRITICAL)
  Penicillins + penicillin allergy → Anaphylaxis (CRITICAL)

LangGraph integration
---------------------
Reads from state:
    state["prescription_medicines"]      : list[dict]  — new Rx from Prescription Agent
    state["prescription_prompt_block"]   : str
    state["active_medications"]          : list[dict]  — current patient medications
    state["allergy_warnings"]            : list[str]
    state["chronic_conditions"]          : list[str]
    state["has_chronic_condition"]       : bool
    state["patient_memory_block"]        : str
    state["patient_context"]             : dict
    state["provisional_diagnosis"]       : str
    state["final_confidence"]            : float
    state["routing_decision"]            : str
    state["session_id"]                  : str
    state["patient_id"]                  : str
    state["trace_id"]                    : str | None

Writes to state:
    state["interaction_alerts"]          : list[dict]  — all detected interactions
    state["critical_interactions"]       : list[str]   — CRITICAL level descriptions
    state["major_interactions"]          : list[str]   — MAJOR level descriptions
    state["blocked_medicines"]           : list[str]   — medicine names blocked by this agent
    state["prescription_medicines"]      : list[dict]  — updated with blocked flags
    state["interaction_safe"]            : bool        — True if no CRITICAL interactions
    state["routing_decision"]            : str         — may revert to doctor_review
    state["interaction_done"]            : bool
    state["interaction_output"]          : dict        — full structured output
    state["interaction_report"]          : str         — human-readable report

Usage (standalone)
------------------
    from backend.agents.drug_interaction_agent import DrugInteractionAgent

    agent = DrugInteractionAgent()
    result = await agent.run(
        prescription_medicines=[
            {"generic_name": "Paracetamol", "dosage": "500mg", "blocked": False},
            {"generic_name": "Ibuprofen",   "dosage": "400mg", "blocked": False},
        ],
        active_medications=[
            {"medicine": "Warfarin", "dosage": "5mg"},
        ],
        allergy_warnings=[],
        chronic_conditions=["renal failure"],
        session_id="CH_1091",
    )
    print(result["critical_interactions"])
    print(result["interaction_safe"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.drug_interaction_agent import drug_interaction_node

    graph.add_node("drug_interaction", drug_interaction_node)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.drug_interaction_agent")

# ── Model config ──────────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.05      # very low — safety-critical task
DEFAULT_MAX_TOKENS  = 1200

# ── Severity levels ───────────────────────────────────────────────────────────
SEV_CRITICAL = "CRITICAL"
SEV_MAJOR    = "MAJOR"
SEV_MODERATE = "MODERATE"
SEV_MINOR    = "MINOR"


# ══════════════════════════════════════════════════════════════════════════════
#  HARD-CODED RULE DATABASE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class InteractionRule:
    drug_a:      str    # keyword to match in medicine A (lowercase)
    drug_b:      str    # keyword to match in medicine B (lowercase)
    severity:    str
    description: str
    mechanism:   str    = ""
    action:      str    = "Flag for doctor review"

INTERACTION_RULES: list[InteractionRule] = [
    # ── Serotonin syndrome ─────────────────────────────────────────────────
    InteractionRule(
        drug_a="maoi",        drug_b="ssri",
        severity=SEV_CRITICAL,
        description="MAOIs + SSRIs: High risk of life-threatening Serotonin Syndrome",
        mechanism="Excessive serotonin accumulation",
        action="BLOCK both medicines — requires specialist review",
    ),
    InteractionRule(
        drug_a="maoi",        drug_b="tramadol",
        severity=SEV_CRITICAL,
        description="MAOIs + Tramadol: Serotonin Syndrome and seizure risk",
        mechanism="Serotonin and norepinephrine excess",
        action="BLOCK Tramadol — contraindicated with MAOIs",
    ),
    # ── Anticoagulant interactions ─────────────────────────────────────────
    InteractionRule(
        drug_a="warfarin",    drug_b="ibuprofen",
        severity=SEV_CRITICAL,
        description="Warfarin + Ibuprofen: Severe bleeding risk — GI hemorrhage",
        mechanism="NSAIDs inhibit platelet function and displace warfarin from plasma proteins",
        action="BLOCK Ibuprofen — use Paracetamol instead",
    ),
    InteractionRule(
        drug_a="warfarin",    drug_b="aspirin",
        severity=SEV_CRITICAL,
        description="Warfarin + Aspirin: Severe bleeding risk",
        mechanism="Additive anticoagulant and antiplatelet effects",
        action="BLOCK Aspirin — only use under specialist supervision",
    ),
    InteractionRule(
        drug_a="warfarin",    drug_b="naproxen",
        severity=SEV_CRITICAL,
        description="Warfarin + Naproxen: Severe bleeding risk",
        mechanism="NSAID-warfarin interaction — INR elevation",
        action="BLOCK Naproxen",
    ),
    # ── ACE inhibitor + ARB dual blockade ──────────────────────────────────
    InteractionRule(
        drug_a="ace inhibitor",  drug_b="arb",
        severity=SEV_CRITICAL,
        description="ACE inhibitor + ARB dual blockade: Hyperkalemia and acute renal failure",
        mechanism="Combined RAAS blockade — excessive aldosterone suppression",
        action="BLOCK combination — use only one RAAS agent",
    ),
    InteractionRule(
        drug_a="enalapril",   drug_b="losartan",
        severity=SEV_CRITICAL,
        description="Enalapril + Losartan: ACE inhibitor + ARB dual RAAS blockade",
        mechanism="Hyperkalemia, hypotension, renal impairment",
        action="BLOCK — do not combine",
    ),
    InteractionRule(
        drug_a="ramipril",    drug_b="telmisartan",
        severity=SEV_CRITICAL,
        description="Ramipril + Telmisartan: Dual RAAS blockade",
        mechanism="Hyperkalemia, hypotension, renal impairment",
        action="BLOCK — use only one RAAS agent",
    ),
    # ── Metformin ─────────────────────────────────────────────────────────
    InteractionRule(
        drug_a="metformin",   drug_b="contrast",
        severity=SEV_CRITICAL,
        description="Metformin + IV contrast: Risk of contrast-induced nephropathy and lactic acidosis",
        mechanism="Contrast impairs renal clearance of metformin",
        action="Hold Metformin 48 hours before and after IV contrast procedures",
    ),
    # ── Statin interactions ────────────────────────────────────────────────
    InteractionRule(
        drug_a="simvastatin", drug_b="clarithromycin",
        severity=SEV_CRITICAL,
        description="Simvastatin + Clarithromycin: Rhabdomyolysis risk",
        mechanism="CYP3A4 inhibition elevates simvastatin plasma levels",
        action="BLOCK Simvastatin during Clarithromycin course — switch to Pravastatin",
    ),
    InteractionRule(
        drug_a="simvastatin", drug_b="erythromycin",
        severity=SEV_MAJOR,
        description="Simvastatin + Erythromycin: Increased rhabdomyolysis risk",
        mechanism="CYP3A4 inhibition",
        action="Consider dose reduction or alternative statin",
    ),
    # ── Fluoroquinolone absorption ─────────────────────────────────────────
    InteractionRule(
        drug_a="ciprofloxacin", drug_b="antacid",
        severity=SEV_MODERATE,
        description="Ciprofloxacin + Antacids: Reduced antibiotic absorption",
        mechanism="Divalent cations chelate fluoroquinolones",
        action="Separate doses by at least 2 hours",
    ),
    InteractionRule(
        drug_a="levofloxacin",  drug_b="antacid",
        severity=SEV_MODERATE,
        description="Levofloxacin + Antacids: Reduced antibiotic absorption",
        mechanism="Divalent cation chelation",
        action="Separate doses by at least 2 hours",
    ),
    # ── Digoxin ───────────────────────────────────────────────────────────
    InteractionRule(
        drug_a="digoxin",     drug_b="amiodarone",
        severity=SEV_CRITICAL,
        description="Digoxin + Amiodarone: Digoxin toxicity risk",
        mechanism="Amiodarone increases digoxin plasma levels",
        action="Reduce digoxin dose by 50% and monitor levels closely",
    ),
    # ── Potassium-sparing diuretics ────────────────────────────────────────
    InteractionRule(
        drug_a="spironolactone", drug_b="ace inhibitor",
        severity=SEV_MAJOR,
        description="Spironolactone + ACE inhibitor: Hyperkalemia risk",
        mechanism="Combined potassium retention",
        action="Monitor potassium levels closely",
    ),
]

# ── Condition-based contraindications ────────────────────────────────────────

@dataclass
class ContraindicationRule:
    condition_keyword:  str    # matches chronic_conditions list (lowercase)
    drug_keyword:       str    # matches medicine name (lowercase)
    severity:           str
    description:        str
    action:             str    = "Consult doctor before use"

CONTRAINDICATION_RULES: list[ContraindicationRule] = [
    ContraindicationRule(
        condition_keyword="asthma",
        drug_keyword="propranolol",
        severity=SEV_CRITICAL,
        description="Non-selective beta-blocker (Propranolol) contraindicated in asthma — can cause fatal bronchospasm",
        action="BLOCK — use cardioselective beta-blocker (Bisoprolol) only if essential",
    ),
    ContraindicationRule(
        condition_keyword="asthma",
        drug_keyword="atenolol",
        severity=SEV_MAJOR,
        description="Beta-blocker (Atenolol) should be used with extreme caution in asthma",
        action="Avoid if possible — monitor respiratory status closely",
    ),
    ContraindicationRule(
        condition_keyword="renal",
        drug_keyword="ibuprofen",
        severity=SEV_CRITICAL,
        description="NSAIDs (Ibuprofen) contraindicated in renal failure — can precipitate acute kidney injury",
        action="BLOCK — use Paracetamol for pain relief instead",
    ),
    ContraindicationRule(
        condition_keyword="renal",
        drug_keyword="naproxen",
        severity=SEV_CRITICAL,
        description="NSAIDs (Naproxen) contraindicated in renal failure",
        action="BLOCK — use Paracetamol",
    ),
    ContraindicationRule(
        condition_keyword="renal",
        drug_keyword="metformin",
        severity=SEV_CRITICAL,
        description="Metformin contraindicated in severe renal failure (eGFR < 30) — lactic acidosis risk",
        action="BLOCK if severe renal impairment — dose adjust or switch to insulin",
    ),
    ContraindicationRule(
        condition_keyword="liver",
        drug_keyword="paracetamol",
        severity=SEV_MAJOR,
        description="High-dose Paracetamol risks hepatotoxicity in liver disease",
        action="Reduce dose to max 2g/day and monitor LFTs",
    ),
    ContraindicationRule(
        condition_keyword="hepatitis",
        drug_keyword="paracetamol",
        severity=SEV_MAJOR,
        description="Paracetamol requires dose reduction in hepatitis patients",
        action="Max 2g/day — avoid regular use",
    ),
    ContraindicationRule(
        condition_keyword="epilepsy",
        drug_keyword="tramadol",
        severity=SEV_CRITICAL,
        description="Tramadol lowers seizure threshold — contraindicated in epilepsy",
        action="BLOCK — use alternative analgesics",
    ),
    ContraindicationRule(
        condition_keyword="diabetes",
        drug_keyword="corticosteroid",
        severity=SEV_MAJOR,
        description="Corticosteroids cause significant hyperglycaemia in diabetic patients",
        action="Monitor blood sugar closely — adjust antidiabetic medication",
    ),
    ContraindicationRule(
        condition_keyword="hypertension",
        drug_keyword="pseudoephedrine",
        severity=SEV_MAJOR,
        description="Pseudoephedrine (decongestant) can raise blood pressure significantly",
        action="Avoid — use saline nasal drops instead",
    ),
]

# ── Allergy class cross-reactions ─────────────────────────────────────────────

ALLERGY_CROSS_REACTIONS: list[tuple[str, str, str]] = [
    # (allergen_keyword, drug_keyword, description)
    ("penicillin",   "amoxicillin",    "Amoxicillin is a penicillin — cross-allergy risk (anaphylaxis)"),
    ("penicillin",   "ampicillin",     "Ampicillin is a penicillin — cross-allergy risk"),
    ("penicillin",   "cephalosporin",  "10% cross-reactivity between penicillin and cephalosporins"),
    ("penicillin",   "cefixime",       "Cefixime (cephalosporin) — possible cross-reactivity with penicillin allergy"),
    ("penicillin",   "ceftriaxone",    "Ceftriaxone (cephalosporin) — possible cross-reactivity with penicillin allergy"),
    ("sulfa",        "cotrimoxazole",  "Cotrimoxazole contains sulfonamide — contraindicated in sulfa allergy"),
    ("sulfa",        "sulfamethoxazole", "Sulfamethoxazole — contraindicated in sulfa allergy"),
    ("sulfa",        "furosemide",     "Furosemide has sulfonamide group — possible cross-reactivity"),
    ("aspirin",      "ibuprofen",      "Cross-reactivity possible between aspirin and NSAIDs"),
    ("aspirin",      "naproxen",       "Cross-reactivity possible between aspirin and NSAIDs"),
    ("codeine",      "tramadol",       "Opioid cross-sensitivity possible"),
]


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class InteractionAlert:
    """A single detected drug interaction or contraindication."""
    medicine_a:   str
    medicine_b:   str    = ""    # empty for condition contraindications
    severity:     str    = SEV_MINOR
    description:  str    = ""
    mechanism:    str    = ""
    action:       str    = ""
    source:       str    = "rule"   # rule | llm

    def to_dict(self) -> dict[str, Any]:
        return {
            "medicine_a":  self.medicine_a,
            "medicine_b":  self.medicine_b,
            "severity":    self.severity,
            "description": self.description,
            "mechanism":   self.mechanism,
            "action":      self.action,
            "source":      self.source,
        }


@dataclass
class InteractionResult:
    """Aggregated output of the Drug Interaction Agent."""
    alerts:               list[InteractionAlert] = field(default_factory=list)
    critical_interactions: list[str]             = field(default_factory=list)
    major_interactions:   list[str]              = field(default_factory=list)
    blocked_medicines:    list[str]              = field(default_factory=list)
    interaction_safe:     bool                   = True
    routing_decision:     str                    = "normal_flow"
    interaction_report:   str                    = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "alerts":               [a.to_dict() for a in self.alerts],
            "critical_interactions": self.critical_interactions,
            "major_interactions":   self.major_interactions,
            "blocked_medicines":    self.blocked_medicines,
            "interaction_safe":     self.interaction_safe,
            "routing_decision":     self.routing_decision,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are a clinical pharmacology AI for MediGraph, an enterprise healthcare platform.

Your task is to check for drug-drug interactions and drug-condition contraindications.

You will receive:
- A list of NEW prescribed medicines
- The patient's ACTIVE medications
- The patient's known conditions

Check for interactions between:
1. New medicines and active medications
2. New medicines against each other (intra-prescription)
3. New medicines and patient conditions (contraindications)

Severity levels:
- CRITICAL  : Life-threatening — must block the medicine
- MAJOR     : Significant risk — flag for doctor review
- MODERATE  : Clinically significant — add warning
- MINOR     : Minimal risk — informational

RULES:
- Be specific — name which medicines interact and why
- Only report real, clinically documented interactions
- Do NOT fabricate interactions
- If no interactions found, return an empty alerts array
- You MUST respond with ONLY valid JSON. No markdown, no preamble.

Required JSON format:
{
  "alerts": [
    {
      "medicine_a": "<new medicine name>",
      "medicine_b": "<interacting medicine or condition>",
      "severity": "<CRITICAL|MAJOR|MODERATE|MINOR>",
      "description": "<clear description of the interaction>",
      "mechanism": "<pharmacological mechanism>",
      "action": "<recommended action>"
    }
  ],
  "overall_safe": <true|false>,
  "summary": "<one sentence interaction summary>"
}"""


# ══════════════════════════════════════════════════════════════════════════════
#  DRUG INTERACTION AGENT
# ══════════════════════════════════════════════════════════════════════════════

class DrugInteractionAgent:
    """
    Performs dual-layer drug interaction checking:
    1. Hard-coded rule engine  (always runs — safety critical)
    2. Groq LLM check          (runs concurrently — catches uncommon interactions)

    Results from both layers are merged, deduplicated, and used to:
    - Block CRITICAL medicines from the prescription
    - Revert routing to doctor_review if CRITICAL interactions found
    - Produce a human-readable interaction report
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
        prescription_medicines:  list[dict],
        active_medications:      Optional[list[dict]]  = None,
        allergy_warnings:        Optional[list[str]]   = None,
        chronic_conditions:      Optional[list[str]]   = None,
        patient_memory_block:    str                   = "",
        provisional_diagnosis:   str                   = "",
        final_confidence:        float                 = 0.0,
        routing_decision:        str                   = "normal_flow",
        session_id:              str                   = "",
        patient_id:              str                   = "",
        trace_id:                Optional[str]         = None,
    ) -> dict[str, Any]:
        """
        Check all prescribed medicines for interactions and contraindications.

        Returns
        -------
        dict with interaction fields to merge into LangGraph state.
        """
        active_medications = active_medications or []
        allergy_warnings   = allergy_warnings   or []
        chronic_conditions = chronic_conditions or []

        # Filter to only unblocked new medicines
        new_medicines = [
            m for m in prescription_medicines
            if not m.get("blocked", False) and m.get("generic_name") or m.get("name")
        ]

        # Extract active med names
        active_med_names = [
            m.get("medicine") or m.get("name") or ""
            for m in active_medications
            if m.get("medicine") or m.get("name")
        ]

        if not new_medicines:
            log.info(
                "Drug interaction check skipped — no active medicines to check (session=%s)",
                session_id,
            )
            result = InteractionResult(
                interaction_safe  = True,
                routing_decision  = routing_decision,
                interaction_report = "No medicines to check for interactions.",
            )
            return self._to_state(result, prescription_medicines)

        # ── Run rule engine and LLM concurrently ─────────────────────────────
        rule_alerts = self._run_rule_engine(
            new_medicines      = new_medicines,
            active_med_names   = active_med_names,
            allergy_warnings   = allergy_warnings,
            chronic_conditions = chronic_conditions,
        )

        llm_alerts: list[InteractionAlert] = []
        try:
            llm_alerts = await self._llm_check(
                new_medicines      = new_medicines,
                active_med_names   = active_med_names,
                chronic_conditions = chronic_conditions,
                patient_memory_block = patient_memory_block,
            )
        except Exception as exc:
            log.warning("LLM interaction check failed, using rules only: %s", exc)

        # ── Merge and deduplicate ─────────────────────────────────────────────
        all_alerts = self._merge_alerts(rule_alerts, llm_alerts)

        # ── Build result ──────────────────────────────────────────────────────
        result = self._build_result(
            alerts           = all_alerts,
            routing_decision = routing_decision,
        )

        # ── Apply blocks to prescription_medicines ────────────────────────────
        updated_medicines = self._apply_interaction_blocks(
            prescription_medicines = prescription_medicines,
            blocked_names          = result.blocked_medicines,
        )

        # ── Build human-readable report ───────────────────────────────────────
        result.interaction_report = self._build_report(result, new_medicines)

        log.info(
            "Drug interaction check complete | alerts=%d | critical=%d | "
            "blocked=%d | safe=%s | session=%s",
            len(result.alerts),
            len(result.critical_interactions),
            len(result.blocked_medicines),
            result.interaction_safe,
            session_id,
        )

        return self._to_state(result, updated_medicines)

    # ══════════════════════════════════════════════════════════════════════════
    #  RULE ENGINE
    # ══════════════════════════════════════════════════════════════════════════

    def _run_rule_engine(
        self,
        new_medicines:      list[dict],
        active_med_names:   list[str],
        allergy_warnings:   list[str],
        chronic_conditions: list[str],
    ) -> list[InteractionAlert]:
        """
        Apply all hard-coded rules.  This always runs — it is the safety net.
        """
        alerts: list[InteractionAlert] = []
        new_names_lower = [
            (m.get("generic_name") or m.get("name") or "").lower()
            for m in new_medicines
        ]
        active_lower = [n.lower() for n in active_med_names]
        conditions_lower = [c.lower() for c in chronic_conditions]

        # ── Drug-drug interaction rules ───────────────────────────────────────
        for rule in INTERACTION_RULES:
            for new_name in new_names_lower:
                # Check new medicine vs active medications
                for active_name in active_lower:
                    if (rule.drug_a in new_name or rule.drug_a in active_name) and \
                       (rule.drug_b in new_name or rule.drug_b in active_name):
                        if new_name != active_name:  # avoid self-match
                            alerts.append(InteractionAlert(
                                medicine_a  = new_name.title(),
                                medicine_b  = active_name.title(),
                                severity    = rule.severity,
                                description = rule.description,
                                mechanism   = rule.mechanism,
                                action      = rule.action,
                                source      = "rule",
                            ))

                # Check new medicine vs other new medicines (intra-Rx)
                for other_name in new_names_lower:
                    if other_name != new_name:
                        if (rule.drug_a in new_name and rule.drug_b in other_name) or \
                           (rule.drug_b in new_name and rule.drug_a in other_name):
                            alerts.append(InteractionAlert(
                                medicine_a  = new_name.title(),
                                medicine_b  = other_name.title(),
                                severity    = rule.severity,
                                description = f"Intra-prescription: {rule.description}",
                                mechanism   = rule.mechanism,
                                action      = rule.action,
                                source      = "rule",
                            ))

        # ── Condition contraindications ───────────────────────────────────────
        for cr in CONTRAINDICATION_RULES:
            for condition in conditions_lower:
                if cr.condition_keyword in condition:
                    for new_name in new_names_lower:
                        if cr.drug_keyword in new_name:
                            alerts.append(InteractionAlert(
                                medicine_a  = new_name.title(),
                                medicine_b  = condition.title(),
                                severity    = cr.severity,
                                description = cr.description,
                                action      = cr.action,
                                source      = "rule",
                            ))

        # ── Allergy cross-reactions ───────────────────────────────────────────
        allergen_keywords = self._extract_allergen_keywords(allergy_warnings)
        for allergen_kw in allergen_keywords:
            for new_name in new_names_lower:
                for allergen_key, drug_key, desc in ALLERGY_CROSS_REACTIONS:
                    if allergen_kw in allergen_key and drug_key in new_name:
                        alerts.append(InteractionAlert(
                            medicine_a  = new_name.title(),
                            medicine_b  = f"Allergy: {allergen_kw.title()}",
                            severity    = SEV_CRITICAL,
                            description = desc,
                            action      = f"BLOCK {new_name.title()} — allergy cross-reaction risk",
                            source      = "rule",
                        ))

        return alerts

    @staticmethod
    def _extract_allergen_keywords(allergy_warnings: list[str]) -> list[str]:
        """Extract allergen keywords from allergy warning strings."""
        keywords: list[str] = []
        for w in allergy_warnings:
            m = re.search(r"allergy to ([A-Za-z\s\-]+?)(?:\s*\[|$)", w, re.IGNORECASE)
            if m:
                keywords.append(m.group(1).strip().lower())
        return keywords

    # ══════════════════════════════════════════════════════════════════════════
    #  LLM INTERACTION CHECK
    # ══════════════════════════════════════════════════════════════════════════

    async def _llm_check(
        self,
        new_medicines:       list[dict],
        active_med_names:    list[str],
        chronic_conditions:  list[str],
        patient_memory_block: str,
    ) -> list[InteractionAlert]:
        groq = self._get_groq()
        if not groq:
            return []

        new_meds_str = "\n".join([
            f"  • {m.get('generic_name') or m.get('name')} {m.get('dosage', '')} "
            f"— {m.get('frequency', '')} ({m.get('route', 'Oral')})"
            for m in new_medicines
        ])
        active_str = (
            "\n".join(f"  • {n}" for n in active_med_names)
            if active_med_names else "  None"
        )
        conditions_str = (
            ", ".join(chronic_conditions) if chronic_conditions else "None"
        )

        user_message = (
            f"Check for drug interactions:\n\n"
            f"NEW PRESCRIBED MEDICINES:\n{new_meds_str}\n\n"
            f"PATIENT'S ACTIVE MEDICATIONS:\n{active_str}\n\n"
            f"PATIENT'S CONDITIONS: {conditions_str}\n\n"
            f"PATIENT CONTEXT:\n"
            f"{patient_memory_block[:400] if patient_memory_block else 'Not available'}"
        )

        def _call() -> str:
            resp = groq.chat.completions.create(
                model       = self.model,
                messages    = [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
                temperature = self.temperature,
                max_tokens  = self.max_tokens,
            )
            return resp.choices[0].message.content.strip()

        raw = await asyncio.to_thread(_call)
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            log.warning("Could not parse LLM interaction JSON: %s", raw[:200])
            return []

        alerts: list[InteractionAlert] = []
        for a in parsed.get("alerts", []):
            alerts.append(InteractionAlert(
                medicine_a  = a.get("medicine_a", ""),
                medicine_b  = a.get("medicine_b", ""),
                severity    = a.get("severity", SEV_MINOR).upper(),
                description = a.get("description", ""),
                mechanism   = a.get("mechanism", ""),
                action      = a.get("action", ""),
                source      = "llm",
            ))
        return alerts

    # ══════════════════════════════════════════════════════════════════════════
    #  MERGE & DEDUP
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _merge_alerts(
        rule_alerts: list[InteractionAlert],
        llm_alerts:  list[InteractionAlert],
    ) -> list[InteractionAlert]:
        """
        Merge rule-based and LLM alerts, deduplicating by medicine pair.
        Rule-based alerts take precedence over LLM alerts for the same pair.
        """
        merged: list[InteractionAlert] = list(rule_alerts)
        seen_pairs: set[frozenset] = {
            frozenset([a.medicine_a.lower(), a.medicine_b.lower()])
            for a in rule_alerts
        }

        for alert in llm_alerts:
            pair = frozenset([alert.medicine_a.lower(), alert.medicine_b.lower()])
            if pair not in seen_pairs and alert.medicine_a:
                merged.append(alert)
                seen_pairs.add(pair)

        # Sort by severity (CRITICAL first)
        severity_order = {SEV_CRITICAL: 0, SEV_MAJOR: 1, SEV_MODERATE: 2, SEV_MINOR: 3}
        merged.sort(key=lambda a: severity_order.get(a.severity, 4))
        return merged

    # ══════════════════════════════════════════════════════════════════════════
    #  RESULT BUILDING
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_result(
        alerts:           list[InteractionAlert],
        routing_decision: str,
    ) -> InteractionResult:
        result = InteractionResult(
            alerts           = alerts,
            routing_decision = routing_decision,
        )

        critical: list[str] = []
        major:    list[str] = []
        blocked:  set[str]  = set()

        for alert in alerts:
            if alert.severity == SEV_CRITICAL:
                critical.append(alert.description)
                # Block the new medicine (medicine_a is always the new one)
                if alert.medicine_a and "BLOCK" in alert.action.upper():
                    blocked.add(alert.medicine_a)
            elif alert.severity == SEV_MAJOR:
                major.append(alert.description)

        result.critical_interactions = critical
        result.major_interactions    = major
        result.blocked_medicines     = list(blocked)

        # Any CRITICAL interaction triggers doctor_review
        if critical:
            result.interaction_safe  = False
            result.routing_decision  = "doctor_review"
        else:
            result.interaction_safe  = True

        return result

    @staticmethod
    def _apply_interaction_blocks(
        prescription_medicines: list[dict],
        blocked_names:          list[str],
    ) -> list[dict]:
        """
        Mark medicines in the prescription as blocked based on interaction results.
        Returns the updated prescription_medicines list.
        """
        if not blocked_names:
            return prescription_medicines

        blocked_lower = {n.lower() for n in blocked_names}
        updated = []
        for med in prescription_medicines:
            med_copy = dict(med)
            name = (med.get("generic_name") or med.get("name") or "").lower()
            if name in blocked_lower or any(b in name for b in blocked_lower):
                med_copy["blocked"] = True
                if not med_copy.get("block_reason"):
                    med_copy["block_reason"] = "Blocked due to drug interaction"
            updated.append(med_copy)
        return updated

    @staticmethod
    def _build_report(
        result:        InteractionResult,
        new_medicines: list[dict],
    ) -> str:
        """Build a human-readable interaction report."""
        med_names = [
            m.get("generic_name") or m.get("name") or "Unknown"
            for m in new_medicines
        ]

        lines = [
            "=== DRUG INTERACTION REPORT ===",
            f"Medicines Checked : {', '.join(med_names)}",
            f"Total Alerts      : {len(result.alerts)}",
            f"Critical          : {len(result.critical_interactions)}",
            f"Major             : {len(result.major_interactions)}",
            f"Overall Safe      : {'YES ✔' if result.interaction_safe else 'NO ✗'}",
            f"Routing           : {result.routing_decision.upper()}",
        ]

        if result.critical_interactions:
            lines.append("\n🚨 CRITICAL INTERACTIONS:")
            for c in result.critical_interactions:
                lines.append(f"  • {c}")

        if result.major_interactions:
            lines.append("\n⚠ MAJOR INTERACTIONS:")
            for m in result.major_interactions:
                lines.append(f"  • {m}")

        if result.blocked_medicines:
            lines.append(f"\n⛔ BLOCKED MEDICINES: {', '.join(result.blocked_medicines)}")

        moderate = [a for a in result.alerts if a.severity == SEV_MODERATE]
        if moderate:
            lines.append("\n📋 MODERATE INTERACTIONS (informational):")
            for a in moderate:
                lines.append(f"  • {a.description}")
                lines.append(f"    Action: {a.action}")

        lines.append("================================")
        return "\n".join(lines)

    # ══════════════════════════════════════════════════════════════════════════
    #  STATE CONVERSION
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _to_state(
        result:                 InteractionResult,
        updated_medicines:      list[dict],
    ) -> dict[str, Any]:
        return {
            "interaction_alerts":      [a.to_dict() for a in result.alerts],
            "critical_interactions":   result.critical_interactions,
            "major_interactions":      result.major_interactions,
            "blocked_medicines":       result.blocked_medicines,
            "prescription_medicines":  updated_medicines,
            "interaction_safe":        result.interaction_safe,
            "routing_decision":        result.routing_decision,
            "interaction_done":        True,
            "interaction_output":      result.to_dict(),
            "interaction_report":      result.interaction_report,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = DrugInteractionAgent()


async def drug_interaction_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Drug Interaction Agent.

    Reads from state:
        state["prescription_medicines"]    : list[dict]
        state["prescription_prompt_block"] : str
        state["active_medications"]        : list[dict]
        state["allergy_warnings"]          : list[str]
        state["chronic_conditions"]        : list[str]
        state["has_chronic_condition"]     : bool
        state["patient_memory_block"]      : str
        state["patient_context"]           : dict
        state["provisional_diagnosis"]     : str
        state["final_confidence"]          : float
        state["routing_decision"]          : str
        state["session_id"]               : str
        state["patient_id"]               : str
        state["trace_id"]                 : str | None

    Writes to state:
        state["interaction_alerts"]        : list[dict]
        state["critical_interactions"]     : list[str]
        state["major_interactions"]        : list[str]
        state["blocked_medicines"]         : list[str]
        state["prescription_medicines"]    : list[dict]   (updated)
        state["interaction_safe"]          : bool
        state["routing_decision"]          : str
        state["interaction_done"]          : bool
        state["interaction_output"]        : dict
        state["interaction_report"]        : str
    """
    result = await _agent.run(
        prescription_medicines = state.get("prescription_medicines", []),
        active_medications     = state.get("active_medications", []),
        allergy_warnings       = state.get("allergy_warnings", []),
        chronic_conditions     = state.get("chronic_conditions", []),
        patient_memory_block   = state.get("patient_memory_block", ""),
        provisional_diagnosis  = state.get("provisional_diagnosis", ""),
        final_confidence       = state.get("final_confidence", 0.0),
        routing_decision       = state.get("routing_decision", "normal_flow"),
        session_id             = state.get("session_id", ""),
        patient_id             = state.get("patient_id", ""),
        trace_id               = state.get("trace_id"),
    )
    return {**state, **result}


def interaction_route_selector(state: dict[str, Any]) -> str:
    """
    LangGraph conditional edge selector after drug interaction check.

    Returns:
        "doctor_review" → human_verification_node  (CRITICAL interactions found)
        "normal_flow"   → guardrails_node
    """
    routing = state.get("routing_decision", "normal_flow")
    log.info(
        "Drug interaction routing: %s (safe=%s, critical=%d)",
        routing,
        state.get("interaction_safe", True),
        len(state.get("critical_interactions", [])),
    )
    return routing


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.agents.drug_interaction_agent
    """
    agent = DrugInteractionAgent()

    test_cases = [
        {
            "label": "Warfarin + Ibuprofen (CRITICAL expected)",
            "prescription_medicines": [
                {"generic_name": "Ibuprofen",   "dosage": "400mg", "blocked": False},
                {"generic_name": "Paracetamol", "dosage": "500mg", "blocked": False},
            ],
            "active_medications": [
                {"medicine": "Warfarin", "dosage": "5mg"},
            ],
            "allergy_warnings": [],
            "chronic_conditions": [],
        },
        {
            "label": "Asthma + Propranolol (CRITICAL contraindication expected)",
            "prescription_medicines": [
                {"generic_name": "Propranolol", "dosage": "40mg", "blocked": False},
                {"generic_name": "Salbutamol",  "dosage": "100mcg", "blocked": False},
            ],
            "active_medications": [],
            "allergy_warnings": [],
            "chronic_conditions": ["asthma"],
        },
        {
            "label": "Penicillin allergy + Amoxicillin (CRITICAL allergy cross-react)",
            "prescription_medicines": [
                {"generic_name": "Amoxicillin", "dosage": "500mg", "blocked": False},
                {"generic_name": "Paracetamol", "dosage": "500mg", "blocked": False},
            ],
            "active_medications": [],
            "allergy_warnings": [
                "⛔ ALLERGY CONFLICT: Amoxicillin conflicts with known allergy "
                "to Penicillin [Severity: Severe]"
            ],
            "chronic_conditions": [],
        },
        {
            "label": "Clean prescription — no interactions expected",
            "prescription_medicines": [
                {"generic_name": "Paracetamol", "dosage": "500mg", "blocked": False},
                {"generic_name": "Cetirizine",  "dosage": "10mg",  "blocked": False},
            ],
            "active_medications": [],
            "allergy_warnings": [],
            "chronic_conditions": [],
        },
    ]

    for case in test_cases:
        label = case.pop("label")
        result = await agent.run(**case)
        print(f"\n{'='*60}")
        print(f"Test: {label}")
        print(f"Safe         : {result['interaction_safe']}")
        print(f"Routing      : {result['routing_decision']}")
        print(f"Critical     : {result['critical_interactions']}")
        print(f"Blocked      : {result['blocked_medicines']}")
        print(f"\nReport:\n{result['interaction_report']}")


if __name__ == "__main__":
    asyncio.run(_demo())
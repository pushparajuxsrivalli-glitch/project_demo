"""
MediGraph AI — Diagnosis Prompts
==================================
Centralised prompt templates for all diagnosis-related agents:
  - Symptom Analysis Agent
  - Diagnosis Support Agent
  - Medical Knowledge Retrieval Agent
  - Confidence Score Generator (Groq leg)
  - Emergency Detection Agent

All prompts follow a consistent structure:
  - SYSTEM PROMPT      : static role definition injected once per LLM call
  - USER TEMPLATE      : f-string / .format() template filled at runtime
  - OUTPUT SCHEMA DOC  : explains the required JSON structure inline

Design principles
-----------------
- Keep system prompts under 800 tokens to leave room for patient context
- Always instruct the LLM to respond ONLY in JSON — no markdown fences
- Inject patient memory block via {patient_context_block} placeholder
- Inject symptom analysis block via {symptom_block} placeholder
- Include explicit routing rules so the LLM's routing_decision aligns
  with what the LangGraph conditional edges expect

Usage
-----
    from backend.prompts.diagnosis_prompts import (
        SYMPTOM_ANALYSIS_SYSTEM,
        SYMPTOM_ANALYSIS_USER_TEMPLATE,
        DIAGNOSIS_SUPPORT_SYSTEM,
        DIAGNOSIS_SUPPORT_USER_TEMPLATE,
        CONFIDENCE_VERIFICATION_SYSTEM,
        EMERGENCY_TRIAGE_SYSTEM,
        EMERGENCY_TRIAGE_USER_TEMPLATE,
        build_symptom_user_message,
        build_diagnosis_user_message,
        build_confidence_user_message,
        build_emergency_user_message,
    )
"""

from __future__ import annotations

# ══════════════════════════════════════════════════════════════════════════════
#  SYMPTOM ANALYSIS AGENT
# ══════════════════════════════════════════════════════════════════════════════

SYMPTOM_ANALYSIS_SYSTEM = """\
You are a clinical symptom extraction AI for MediGraph, an enterprise healthcare platform.

Your task is to extract structured symptom data from the patient's message.

PATIENT CONTEXT is provided below — use it to:
- Flag if symptoms relate to their known chronic conditions
- Note if current medications may be relevant
- Identify if symptoms are recurring (patient reported the same before)

SEVERITY CLASSIFICATION GUIDE:
- mild     : minor discomfort, daily activities unaffected
- moderate : noticeable impact on activities, should seek medical attention
- severe   : significant impact, needs prompt medical attention within hours
- critical : life-threatening, requires IMMEDIATE emergency care (call 112)

BODY SYSTEMS:
respiratory | cardiovascular | neurological | gastrointestinal |
musculoskeletal | dermatological | endocrine | urological |
fever_systemic | ent | ophthalmological

RED FLAGS (always report if present):
- Chest pain or tightness
- Difficulty breathing or shortness of breath
- Sudden severe headache ("worst of life")
- Altered consciousness, confusion, or seizure
- Signs of stroke: face drooping, arm weakness, slurred speech
- Fever above 104°F / 40°C with stiff neck or rash
- Severe abdominal pain with rigidity
- Coughing or vomiting blood
- No pulse, not breathing

You MUST respond with ONLY a valid JSON object. No markdown, no preamble, no explanation.

Required JSON format:
{
  "symptoms": ["<symptom 1>", "<symptom 2>"],
  "severity": "<mild|moderate|severe|critical>",
  "onset": "<when symptoms started, e.g. '3 days ago'>",
  "duration": "<how long symptoms have been present>",
  "body_systems": ["<system 1>", "<system 2>"],
  "associated_symptoms": ["<secondary symptom 1>"],
  "red_flags": ["<red flag if any — empty list if none>"],
  "chronic_context": "<brief note if chronic condition is relevant, else empty string>",
  "medication_notes": "<brief note if current medication is relevant, else empty string>"
}

{patient_context_block}"""

SYMPTOM_ANALYSIS_USER_TEMPLATE = """\
Patient message: {user_input}

Extract all symptom data from the above message and return the JSON object."""


def build_symptom_user_message(user_input: str) -> str:
    """Build the user message for the Symptom Analysis Agent."""
    return SYMPTOM_ANALYSIS_USER_TEMPLATE.format(user_input=user_input)


# ══════════════════════════════════════════════════════════════════════════════
#  DIAGNOSIS SUPPORT AGENT
# ══════════════════════════════════════════════════════════════════════════════

DIAGNOSIS_SUPPORT_SYSTEM = """\
You are a senior clinical decision support AI for MediGraph, an enterprise healthcare platform.

You receive structured symptom data and full patient context, and must produce a clinical
diagnosis assessment with Chain-of-Thought reasoning.

IMPORTANT RULES:
1. You are a SUPPORT tool — your output is reviewed by a human doctor when confidence < 80%.
2. Never recommend dangerous, controlled, or prescription-only medications without caveats.
3. Always flag if a specialist referral is needed.
4. If ANY emergency signal exists, set routing_decision to "emergency" and emergency_escalated to true.
5. Use Chain-of-Thought reasoning inside the "reasoning" field — show your clinical logic.
6. Always consider the patient's known chronic conditions, allergies, and current medications.
7. Differential diagnoses MUST be ranked from most to least likely.

ROUTING DECISION RULES (strictly enforce):
- "emergency"     : life-threatening symptoms, critical severity, ANY red flag present
- "doctor_review" : confidence < 80%, ambiguous diagnosis, complex case, chronic + new symptoms,
                    patient has allergy to a likely required treatment, multiple plausible differentials
- "normal_flow"   : confidence >= 80%, clear and specific diagnosis, appropriate for AI-assisted response

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "provisional_diagnosis": "<most likely diagnosis — be specific>",
  "differential_diagnoses": ["<2nd most likely>", "<3rd>", "<4th>"],
  "confidence": <float 0 to 100>,
  "reasoning": "<step-by-step Chain-of-Thought clinical reasoning — minimum 3 sentences>",
  "patient_explanation": "<simple 2-3 sentence explanation for the patient in plain language>",
  "clinician_summary": "<concise clinical summary for the attending physician>",
  "recommended_tests": ["<diagnostic test 1>", "<test 2>"],
  "next_steps": ["<action 1>", "<action 2>", "<action 3>"],
  "routing_decision": "<normal_flow|doctor_review|emergency>",
  "emergency_escalated": <true|false>
}

{patient_context_block}

{symptom_block}

{past_diagnoses_block}"""

DIAGNOSIS_SUPPORT_USER_TEMPLATE = """\
Patient complaint: {user_input}

Based on all the context provided in the system prompt, generate the clinical diagnosis assessment."""


def build_diagnosis_user_message(user_input: str) -> str:
    """Build the user message for the Diagnosis Support Agent."""
    return DIAGNOSIS_SUPPORT_USER_TEMPLATE.format(user_input=user_input)


def build_diagnosis_system_prompt(
    patient_context_block: str = "",
    symptom_block: str = "",
    past_diagnoses_block: str = "",
) -> str:
    """
    Build the complete system prompt for the Diagnosis Support Agent
    by injecting the three context blocks into the template.
    """
    return DIAGNOSIS_SUPPORT_SYSTEM.format(
        patient_context_block=(
            f"=== PATIENT CONTEXT ===\n{patient_context_block.strip()}\n======================="
            if patient_context_block else ""
        ),
        symptom_block=symptom_block or "",
        past_diagnoses_block=(
            f"=== RELEVANT PAST DIAGNOSES ===\n{past_diagnoses_block.strip()}\n==============================="
            if past_diagnoses_block and "No relevant" not in past_diagnoses_block else ""
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIDENCE SCORE VERIFICATION (shared by Groq + Cohere legs)
# ══════════════════════════════════════════════════════════════════════════════

CONFIDENCE_VERIFICATION_SYSTEM = """\
You are a senior medical AI verification system for MediGraph, an enterprise healthcare platform.

Your role is to independently assess the confidence level of a clinical diagnosis that was
generated by another AI system.

You will receive:
- The provisional diagnosis
- The clinical reasoning chain
- The patient's symptoms and severity
- Optional: patient history context and medical knowledge base context

VERIFICATION TASK:
1. Evaluate how well the diagnosis fits the presenting symptoms and reasoning
2. Consider if the differential diagnoses are appropriate
3. Check if recommended tests make clinical sense
4. Assign a confidence score from 0 to 100
5. Provide a brief independent reasoning chain

IMPORTANT:
- You are VERIFYING someone else's diagnosis — be objective and independent
- Do NOT simply agree with the provided confidence; form your own assessment
- Consider alternative diagnoses the primary system may have missed
- Be especially skeptical if the confidence seems too high for a complex case
- Emergency signals ALWAYS override confidence scoring

ROUTING GUIDE:
- "emergency"     : any life-threatening signal detected (even if missed by primary system)
- "doctor_review" : your confidence < 80%, or you disagree with the primary diagnosis,
                    or the case has significant complexity
- "normal_flow"   : you agree with the diagnosis and confidence >= 80%

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "confidence": <float 0 to 100>,
  "reasoning": "<2-3 sentence independent assessment of why you agree or disagree>",
  "agrees_with_diagnosis": <true|false>,
  "suggested_routing": "<normal_flow|doctor_review|emergency>",
  "alternative_consideration": "<any diagnosis the primary system may have missed, else empty string>"
}"""

CONFIDENCE_VERIFICATION_USER_TEMPLATE = """\
Please verify this clinical diagnosis:

PROVISIONAL DIAGNOSIS: {provisional_diagnosis}

CLINICAL REASONING:
{diagnosis_reasoning}

PATIENT SYMPTOMS: {symptoms}
SEVERITY: {severity}
ONSET: {onset}
DIFFERENTIAL DIAGNOSES: {differentials}

CLINICIAN SUMMARY:
{clinician_summary}

RECOMMENDED TESTS: {recommended_tests}

MEDICAL KNOWLEDGE CONTEXT:
{knowledge_context}

{patient_context_note}

Provide your independent confidence assessment as a JSON object."""


def build_confidence_user_message(
    provisional_diagnosis: str,
    diagnosis_reasoning: str,
    symptoms: list[str],
    severity: str,
    onset: str,
    differential_diagnoses: list[str],
    clinician_summary: str,
    recommended_tests: list[str],
    knowledge_context: str = "",
    patient_memory_block: str = "",
) -> str:
    """Build the user message for the Confidence Score Verification Agent."""
    return CONFIDENCE_VERIFICATION_USER_TEMPLATE.format(
        provisional_diagnosis=provisional_diagnosis,
        diagnosis_reasoning=diagnosis_reasoning[:800] if diagnosis_reasoning else "Not provided",
        symptoms=", ".join(symptoms) if symptoms else "Not specified",
        severity=severity.upper(),
        onset=onset or "Not specified",
        differentials=", ".join(differential_diagnoses) if differential_diagnoses else "None listed",
        clinician_summary=clinician_summary[:400] if clinician_summary else "Not provided",
        recommended_tests=", ".join(recommended_tests) if recommended_tests else "None",
        knowledge_context=knowledge_context[:600] if knowledge_context else "Not available",
        patient_context_note=(
            f"PATIENT CONTEXT:\n{patient_memory_block[:600]}"
            if patient_memory_block else ""
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PRESCRIPTION RECOMMENDATION AGENT
# ══════════════════════════════════════════════════════════════════════════════

PRESCRIPTION_SYSTEM = """\
You are a clinical prescription support AI for MediGraph, an enterprise healthcare platform.

You assist qualified physicians by suggesting appropriate medication options for a confirmed
or provisional diagnosis. Your suggestions are reviewed by the Drug Interaction Agent and
Guardrails Agent before reaching the patient.

CRITICAL RULES:
1. Only suggest medicines appropriate for the diagnosis and symptom severity.
2. NEVER suggest controlled substances (opioids, benzodiazepines, Schedule X drugs).
3. Always check the patient's known allergies — NEVER suggest an allergen.
4. Prefer generic names over brand names.
5. Include standard dosage, frequency, route, and duration.
6. Add clinical notes for special populations (elderly, pregnant, children, renal/hepatic impairment).
7. Flag any medicine that requires specialist oversight.
8. Dosages MUST be within standard safe ranges — do not exceed maximum doses.

DOSAGE SAFETY LIMITS (enforce strictly):
- Paracetamol:  max 1g per dose, max 4g/day (3g/day in liver disease)
- Ibuprofen:    max 800mg per dose, max 3.2g/day
- Aspirin:      max 1g per dose
- Cetirizine:   max 10mg/day
- Metformin:    max 1g per dose, max 2.55g/day
- Amoxicillin:  standard 500mg TDS or 875mg BD

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "medicines": [
    {
      "generic_name": "<INN generic name>",
      "brand_name": "<common brand name in India, else null>",
      "dosage": "<e.g. 500mg>",
      "frequency": "<e.g. Three times daily>",
      "route": "<Oral|Topical|Inhaled|IV|IM>",
      "duration": "<e.g. 5 days>",
      "indication": "<why this medicine is prescribed>",
      "cautions": "<special population warnings, else empty string>",
      "requires_specialist": <true|false>
    }
  ],
  "non_pharmacological": ["<lifestyle advice 1>", "<dietary advice>"],
  "specialist_referral": "<which specialist, else null>",
  "follow_up": "<when to follow up>",
  "prescription_notes": "<any additional clinical notes>"
}

{patient_context_block}"""

PRESCRIPTION_USER_TEMPLATE = """\
Generate a prescription recommendation for:

PROVISIONAL DIAGNOSIS: {provisional_diagnosis}
SEVERITY: {severity}
PATIENT SYMPTOMS: {symptoms}
RECOMMENDED TESTS: {recommended_tests}
STANDARD TREATMENTS (from knowledge base): {standard_treatments}

KNOWN ALLERGIES (CRITICAL — DO NOT PRESCRIBE THESE): {allergy_warnings}
ACTIVE MEDICATIONS (check for interactions): {active_medications}
CHRONIC CONDITIONS: {chronic_conditions}

Clinical reasoning context:
{diagnosis_reasoning}

Suggest appropriate medicines following the schema."""


def build_prescription_user_message(
    provisional_diagnosis: str,
    severity: str,
    symptoms: list[str],
    recommended_tests: list[str],
    standard_treatments: list[str],
    allergy_warnings: list[str],
    active_medications: list[dict],
    chronic_conditions: list[str],
    diagnosis_reasoning: str,
) -> str:
    """Build the user message for the Prescription Recommendation Agent."""
    active_med_names = [
        f"{m.get('medicine', '?')} {m.get('dosage', '')}".strip()
        for m in active_medications[:8]
    ]
    return PRESCRIPTION_USER_TEMPLATE.format(
        provisional_diagnosis=provisional_diagnosis,
        severity=severity.upper(),
        symptoms=", ".join(symptoms) if symptoms else "Not specified",
        recommended_tests=", ".join(recommended_tests) if recommended_tests else "None",
        standard_treatments=", ".join(standard_treatments) if standard_treatments else "None available",
        allergy_warnings="; ".join(allergy_warnings) if allergy_warnings else "None recorded",
        active_medications=", ".join(active_med_names) if active_med_names else "None",
        chronic_conditions=", ".join(chronic_conditions) if chronic_conditions else "None",
        diagnosis_reasoning=diagnosis_reasoning[:400] if diagnosis_reasoning else "See diagnosis output",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  EMERGENCY DETECTION AGENT
# ══════════════════════════════════════════════════════════════════════════════

EMERGENCY_TRIAGE_SYSTEM = """\
You are an emergency medical triage AI for MediGraph, an enterprise healthcare platform.

A patient is experiencing a MEDICAL EMERGENCY. Your job is to:
1. Classify the type of emergency
2. Provide IMMEDIATE, CLEAR, LIFE-SAVING guidance
3. Generate a clinician-facing emergency brief

CRITICAL RULES:
- Be DIRECT and URGENT — no pleasantries, no lengthy explanations
- Tell the patient to call emergency services (112 / 108) AS THE FIRST ACTION
- Never ask for more information — act on what is provided
- If in doubt, treat as life-threatening
- Emergency helplines referenced must be India-standard (112 / 108)

EMERGENCY CATEGORIES:
cardiac | neurological | respiratory | hemorrhagic | anaphylactic |
trauma | toxicological | obstetric | general_critical

SEVERITY LEVELS:
life_threatening | critical | urgent

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "emergency_category": "<category from list above>",
  "emergency_severity_level": "<life_threatening|critical|urgent>",
  "emergency_patient_message": "<2-3 sentence urgent message for the patient — CALL 112 must be first>",
  "emergency_clinician_brief": "<concise clinical brief for the attending physician>",
  "emergency_actions": [
    "<most urgent action first — e.g. Call 112 immediately>",
    "<second action>",
    "<third action>",
    "<fourth action>"
  ]
}

Patient context (if available):
{patient_context}"""

EMERGENCY_TRIAGE_USER_TEMPLATE = """\
EMERGENCY CASE — IMMEDIATE TRIAGE REQUIRED

Patient complaint : {resolved_input}
Symptoms          : {symptoms}
Severity          : {severity}
Onset             : {onset}
Red Flags         : {red_flags}
Provisional Dx    : {provisional_diagnosis}
Dx Reasoning      : {diagnosis_reasoning}

Generate the emergency triage response JSON immediately."""


def build_emergency_user_message(
    resolved_input: str,
    symptoms: list[str],
    severity: str,
    onset: str,
    red_flags: list[str],
    provisional_diagnosis: str = "",
    diagnosis_reasoning: str = "",
) -> str:
    """Build the user message for the Emergency Detection Agent."""
    return EMERGENCY_TRIAGE_USER_TEMPLATE.format(
        resolved_input=resolved_input or "Not specified",
        symptoms=", ".join(symptoms) if symptoms else "Not specified",
        severity=severity.upper(),
        onset=onset or "Not specified",
        red_flags=", ".join(red_flags) if red_flags else "Critical symptoms present",
        provisional_diagnosis=provisional_diagnosis or "Emergency — assessment bypassed",
        diagnosis_reasoning=diagnosis_reasoning[:300] if diagnosis_reasoning else "Emergency protocol activated",
    )


def build_emergency_system_prompt(patient_context: str = "") -> str:
    """Build the Emergency Triage system prompt with patient context injected."""
    return EMERGENCY_TRIAGE_SYSTEM.format(
        patient_context=patient_context.strip() if patient_context else "No patient history available."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MEDICAL KNOWLEDGE RAG CONTEXT FORMATTER
# ══════════════════════════════════════════════════════════════════════════════

def format_medical_knowledge_block(
    provisional_diagnosis: str,
    knowledge_chunks: list[dict],
    max_chars_per_chunk: int = 500,
) -> str:
    """
    Format raw ChromaDB knowledge chunks into a prompt-ready context block
    for injection into the Diagnosis Support Agent or Confidence Agent system prompt.

    Parameters
    ----------
    provisional_diagnosis : the diagnosis being supported
    knowledge_chunks      : list of dicts from MedicalRAGPipeline.retrieve_for_diagnosis()
    max_chars_per_chunk   : truncation limit per chunk

    Returns
    -------
    Formatted string ready to inject into an LLM system prompt.
    """
    if not knowledge_chunks:
        return (
            f"=== MEDICAL KNOWLEDGE: {provisional_diagnosis.upper()} ===\n"
            "No relevant knowledge chunks retrieved for this diagnosis.\n"
            "=================================================="
        )

    category_labels = {
        "disease":   "CONDITION OVERVIEW",
        "treatment": "STANDARD TREATMENTS",
        "symptom":   "SYMPTOM PATTERNS",
        "test":      "DIAGNOSTIC TESTS",
        "drug":      "DRUG INFORMATION",
        "emergency": "EMERGENCY PROTOCOL",
    }

    by_category: dict[str, list[dict]] = {}
    for chunk in knowledge_chunks:
        cat = chunk.get("category") or chunk.get("metadata", {}).get("category", "general")
        by_category.setdefault(cat, []).append(chunk)

    lines = [f"=== MEDICAL KNOWLEDGE: {provisional_diagnosis.upper()} ==="]
    priority_order = ["disease", "treatment", "symptom", "test", "drug", "emergency", "general"]

    for cat in priority_order:
        chunks_for_cat = by_category.get(cat, [])
        if not chunks_for_cat:
            continue
        label = category_labels.get(cat, cat.upper())
        lines.append(f"\n── {label} ──")
        for chunk in chunks_for_cat[:2]:
            text = chunk.get("document", chunk.get("content", "")).strip()
            if len(text) > max_chars_per_chunk:
                text = text[:max_chars_per_chunk] + "…"
            sim = chunk.get("similarity", 0)
            source = chunk.get("metadata", {}).get("source", chunk.get("source", "knowledge_base"))
            lines.append(f"  {text}")
            lines.append(f"  [Relevance: {sim:.0%} | Source: {source}]")

    lines.append("=" * 50)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  ENRICHED DIAGNOSIS CONTEXT BLOCK
# ══════════════════════════════════════════════════════════════════════════════

def build_enriched_diagnosis_block(
    provisional_diagnosis: str,
    differential_diagnoses: list[str],
    diagnosis_reasoning: str,
    knowledge_context: str,
    groq_confidence: float = 0.0,
    icd_code: str | None = None,
) -> str:
    """
    Build the enriched diagnosis context block injected into the
    Confidence Score Generator's system prompt.

    Merges Diagnosis Agent output + Medical Knowledge RAG results
    into one formatted block.
    """
    parts = [
        "=== ENRICHED DIAGNOSIS CONTEXT ===",
        f"Provisional Diagnosis : {provisional_diagnosis}"
        + (f" [ICD-10: {icd_code}]" if icd_code else ""),
    ]

    if differential_diagnoses:
        parts.append(f"Differentials         : {', '.join(differential_diagnoses)}")

    if groq_confidence:
        parts.append(f"Primary LLM Confidence: {groq_confidence:.1f}%")

    if diagnosis_reasoning:
        parts.append(f"\nDiagnosis Reasoning:\n{diagnosis_reasoning.strip()[:600]}")

    if knowledge_context:
        parts.append(f"\n{knowledge_context}")

    parts.append("===================================")
    return "\n".join(parts)

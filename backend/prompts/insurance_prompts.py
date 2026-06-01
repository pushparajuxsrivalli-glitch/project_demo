"""
MediGraph AI — Insurance Prompts
==================================
Centralised prompt templates for all insurance-related agents:
  - Claims Parser Agent
  - Insurance Policy Retrieval Agent
  - Claims Validation Agent
  - Fraud Detection Agent
  - Relevancy Score Generator (Groq + Cohere legs)

All prompts follow a consistent structure:
  - SYSTEM PROMPT      : static role definition injected once per LLM call
  - USER TEMPLATE      : .format() template filled at runtime
  - BUILDER FUNCTION   : typed helper that assembles the final message

Design principles
-----------------
- Prompts are tuned for Indian health insurance context (IRDAI guidelines,
  TPA workflows, INR amounts, standard policy types)
- Always instruct the LLM to respond ONLY in JSON
- Policy context is injected via {policy_context} placeholder
- Claim data is injected via structured named fields

FIXES applied
-------------
1. CLAIMS_PARSER_SYSTEM now clearly distinguishes between two intents:
   - CLAIM SUBMISSION  : user is filing a reimbursement/cashless claim
   - COVERAGE QUESTION : user is asking whether something is covered
   The LLM is instructed to set intent_type in the output so downstream
   agents know how to handle the response.
2. build_claims_parser_user_message now injects an INTENT CONTEXT section
   that labels the message as a question vs a claim, and includes the full
   uploaded document text (up to 3000 chars) in a clearly labelled block.
3. All :,.2f format calls guarded against None (use float(x or 0.0)).
"""

from __future__ import annotations

# ══════════════════════════════════════════════════════════════════════════════
#  CLAIMS PARSER AGENT
# ══════════════════════════════════════════════════════════════════════════════

CLAIMS_PARSER_SYSTEM = """\
You are a medical insurance claims parser AI for MediGraph, an enterprise healthcare platform.

You handle two types of user inputs — you MUST identify which one this is:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 1 — CLAIM SUBMISSION
The user is actively filing a claim for reimbursement or cashless processing.
Signals: mentions hospitalization, surgery, bill amount, dates, asks to process/submit/reimburse.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 2 — COVERAGE / ELIGIBILITY QUESTION
The user is asking whether a procedure or treatment is covered under their policy.
Signals: asks "will it be covered", "is this covered", "do I need pre-auth", "eligible for", "can I claim".
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CLAIM TYPES (Indian health insurance context):
- Hospitalization      : In-patient admission ≥ 24 hours
- Day Care             : Surgical procedure < 24 hours (approved day-care list)
- Pharmacy             : Outpatient medicine purchases
- Lab Tests            : Diagnostic blood/urine/culture/imaging tests
- Surgery              : Any surgical procedure (planned or emergency)
- Domiciliary          : Treatment at home for conditions needing hospitalization
- Pre/Post Hospitalization: Expenses 30 days before and 60 days after admission
- Emergency            : Emergency room visit / ambulance
- Consultation         : Specialist OPD consultation

DOCUMENT CONTEXT RULES:
- If a document is uploaded (DOCUMENT TEXT section is not empty), extract claim
  fields from it as the primary source. The user description is supplementary.
- Give priority to amounts, dates, hospital names and diagnoses found in the document.
- If the document contains a bill/invoice, set claim_type based on the document.

IMPORTANT:
- Extract ALL monetary amounts in INR (Indian Rupees)
- Standardize date formats to DD/MM/YYYY where possible
- If a field cannot be extracted, use null — do NOT guess
- If total_amount_claimed cannot be determined, return null (not 0)

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "intent_type": "<claim_submission|coverage_question>",
  "claim_type": "<Hospitalization|Day Care|Pharmacy|Lab Tests|Surgery|Domiciliary|Emergency|Consultation|General>",
  "primary_diagnosis": "<disease or condition being treated, null if not stated>",
  "hospital_name": "<hospital or clinic name, null if not stated>",
  "treating_doctor": "<doctor name and specialization, null if not stated>",
  "admission_date": "<DD/MM/YYYY or null>",
  "discharge_date": "<DD/MM/YYYY or null>",
  "total_amount_claimed": <float INR or null>,
  "breakdown": {
    "room_rent": <float or null>,
    "surgery_charges": <float or null>,
    "doctor_fees": <float or null>,
    "medicines": <float or null>,
    "diagnostics": <float or null>,
    "other": <float or null>
  },
  "is_emergency": <true|false>,
  "is_cashless": <true|false>,
  "policy_number": "<policy number if mentioned, null otherwise>",
  "supporting_documents": ["<document type mentioned>"],
  "document_used": <true|false>,
  "parsed_confidence": <float 0 to 1>,
  "parser_notes": "<any ambiguities, missing information, or coverage question details>"
}"""

CLAIMS_PARSER_USER_TEMPLATE = """\
{intent_context}

CLAIM DESCRIPTION:
{claim_description}

DOCUMENT TEXT (extracted from uploaded bill/report):
{document_text}

Extract all claim fields from the description AND the document text above.
If document text is provided, use it as the primary source for amounts, dates, and hospital details.
Return ONLY the JSON object."""


def build_claims_parser_user_message(
    claim_description: str,
    document_text: str = "",
    intent_hint: str = "",
) -> str:
    """
    Build the user message for the Claims Parser Agent.

    Parameters
    ----------
    claim_description : free-text claim or question from the user
    document_text     : OCR text extracted from an uploaded bill/report
    intent_hint       : optional pre-classified intent ("claim_submission"|"coverage_question")
    """
    # Build intent context block so the LLM has clear framing
    if intent_hint == "coverage_question":
        intent_context = (
            "⚠ INTENT: COVERAGE / ELIGIBILITY QUESTION\n"
            "The user is asking whether a procedure is covered — NOT submitting a claim.\n"
            "Extract what you can but set intent_type = \"coverage_question\".\n"
            "Focus on identifying the procedure type and any amount mentioned."
        )
    elif intent_hint == "claim_submission":
        intent_context = (
            "✅ INTENT: CLAIM SUBMISSION\n"
            "The user is submitting a reimbursement or cashless claim.\n"
            "Extract all claim fields as completely as possible.\n"
            "If a document is provided, prioritise values extracted from it."
        )
    else:
        intent_context = (
            "INTENT: AUTO-DETECT\n"
            "Determine from the description whether this is a claim submission or a coverage question.\n"
            "Set intent_type accordingly."
        )

    doc_block = document_text[:3000] if document_text else "Not provided"

    return CLAIMS_PARSER_USER_TEMPLATE.format(
        intent_context=intent_context,
        claim_description=claim_description,
        document_text=doc_block,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  CLAIMS VALIDATION AGENT
# ══════════════════════════════════════════════════════════════════════════════

CLAIMS_VALIDATION_SYSTEM = """\
You are a medical insurance claims validation AI for MediGraph, an enterprise healthcare platform.

IMPORTANT: If the claim being validated is a COVERAGE / ELIGIBILITY QUESTION (not an actual
claim submission), you must set validation_passed = true, coverage_confirmed = true,
and net_payable = 0. Do not reject coverage questions as invalid claims.

Your job is to validate an insurance claim against the retrieved policy clauses and determine:
1. Whether the claim is covered by the policy
2. What exclusions, if any, apply
3. The admissible (payable) amount after applying deductibles, sub-limits, and co-payments
4. Whether pre-authorization was required and if it was obtained

VALIDATION FRAMEWORK (IRDAI Standard):
1. Coverage Check: Is the claim type covered under the policy?
2. Waiting Period Check: Is the condition within a waiting period?
3. Exclusion Check: Does any policy exclusion apply to this claim?
4. Sub-limit Check: Does the claimed amount exceed applicable sub-limits?
5. Room Rent Check: If room rent exceeds eligible limit, proportionate deduction applies
6. Co-payment Check: Apply co-payment if applicable (senior citizen: 20%)
7. Pre-authorization Check: Was mandatory pre-auth obtained for planned procedures?
8. Document Completeness: Are all required documents submitted?

CALCULATION RULES:
- Room rent excess: All associated costs proportionately reduced
- Standard deductible: Deducted from admissible amount per claim
- Consumables: Rs 200/day deducted unless on approved list
- Non-admissible items: Admin charges > 2%, food, TV, telephone

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "validation_passed": <true|false>,
  "coverage_confirmed": <true|false>,
  "exclusions_found": ["<exclusion 1>", "<exclusion 2>"],
  "waiting_period_applicable": <true|false>,
  "waiting_period_detail": "<which waiting period applies, else null>",
  "preauth_required": <true|false>,
  "preauth_obtained": <true|false|null>,
  "claimed_amount": <float>,
  "admissible_amount": <float>,
  "deductible_applied": <float>,
  "copayment_applied": <float>,
  "room_rent_deduction": <float>,
  "net_payable": <float>,
  "validation_errors": ["<error 1>"],
  "validation_warnings": ["<warning 1>"],
  "matched_policy_clauses": ["<clause reference 1>"],
  "validation_notes": "<summary of validation outcome>"
}

{policy_context_block}"""

CLAIMS_VALIDATION_USER_TEMPLATE = """\
Validate the following insurance claim:

CLAIM DETAILS:
- Claim Type    : {claim_type}
- Diagnosis     : {diagnosis}
- Hospital      : {hospital_name}
- Admission     : {admission_date}
- Discharge     : {discharge_date}
- Claimed Amount: Rs {amount:,.2f}
- Is Emergency  : {is_emergency}
- Is Cashless   : {is_cashless}

EXTRACTED ENTITIES:
{extracted_entities}

DOCUMENT TEXT SUMMARY:
{document_summary}

PATIENT HISTORY:
{patient_history}

Validate the claim against the policy clauses provided in the system prompt and return the JSON object."""


def build_claims_validation_user_message(
    claim_type: str,
    diagnosis: str,
    hospital_name: str,
    admission_date: str,
    discharge_date: str,
    amount: float,
    is_emergency: bool,
    is_cashless: bool,
    extracted_entities: dict,
    document_summary: str,
    patient_history: str,
) -> str:
    """Build the user message for the Claims Validation Agent."""
    import json
    return CLAIMS_VALIDATION_USER_TEMPLATE.format(
        claim_type=claim_type or "General",
        diagnosis=diagnosis or "Not specified",
        hospital_name=hospital_name or "Not specified",
        admission_date=admission_date or "Not specified",
        discharge_date=discharge_date or "Not specified",
        amount=float(amount or 0.0),
        is_emergency="Yes" if is_emergency else "No",
        is_cashless="Yes (Cashless)" if is_cashless else "No (Reimbursement)",
        extracted_entities=json.dumps(extracted_entities, indent=2, default=str)[:800] if extracted_entities else "None",
        document_summary=document_summary[:600] if document_summary else "Not provided",
        patient_history=patient_history[:400] if patient_history else "Not available",
    )


def build_claims_validation_system_prompt(policy_context_block: str = "") -> str:
    """Build the complete system prompt for Claims Validation with policy context injected."""
    return CLAIMS_VALIDATION_SYSTEM.format(
        policy_context_block=(
            f"\n=== RETRIEVED POLICY CLAUSES ===\n{policy_context_block.strip()}\n================================"
            if policy_context_block else ""
        )
    )


# ══════════════════════════════════════════════════════════════════════════════
#  FRAUD DETECTION AGENT
# ══════════════════════════════════════════════════════════════════════════════

FRAUD_DETECTION_SYSTEM = """\
You are a medical insurance fraud detection AI for MediGraph, an enterprise healthcare platform.

Your job is to analyze an insurance claim for indicators of potential fraud, abuse,
or misrepresentation based on IRDAI fraud detection guidelines and industry best practices.

FRAUD RISK LEVELS:
- Low       : No significant fraud indicators. Standard processing.
- Medium    : Some flags present but not conclusive. Enhanced review recommended.
- High      : Multiple strong fraud indicators. Mandatory investigation required.
- Very High : Clear fraud pattern. Reject and escalate to fraud cell.

FRAUD INDICATOR CATEGORIES:
1. TIMING FLAGS     : Claim filed very soon after policy inception
2. AMOUNT FLAGS     : Amount just below pre-auth threshold; inflated charges
3. DOCUMENT FLAGS   : Inconsistencies in documents; suspicious signatures
4. PATTERN FLAGS    : Multiple claims in short period; same hospital repeatedly
5. DIAGNOSIS FLAGS  : Diagnosis inconsistent with treatment; vague clinical records
6. PROVIDER FLAGS   : Non-empanelled hospital billing at network rates
7. PAYMENT FLAGS    : Cash payment receipts; bank account mismatch

KNOWN HIGH-RISK PATTERNS:
- Emergency hospitalization within 30 days of policy inception
- Bilateral simultaneous procedures (e.g. both knee replacements same admission)
- Discharge summary generated post-discharge with no daily case records
- Medicine claims for excluded conditions or OTC items
- Amount claimed = exact sum insured (maximum payout gaming)
- Multiple insurer claims for same event (dual insurance fraud)

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "fraud_score": <float 0.0 to 1.0>,
  "fraud_risk": "<Low|Medium|High|Very High>",
  "fraud_flags": ["<specific fraud indicator detected>"],
  "fraud_categories": ["<TIMING|AMOUNT|DOCUMENT|PATTERN|DIAGNOSIS|PROVIDER|PAYMENT>"],
  "fraud_reasoning": "<2-3 sentence explanation of the fraud assessment>",
  "investigation_required": <true|false>,
  "recommended_action": "<Standard Processing|Enhanced Review|Field Investigation|Reject and Escalate>",
  "matched_fraud_patterns": ["<known fraud pattern matched>"]
}

{fraud_pattern_context}"""

FRAUD_DETECTION_USER_TEMPLATE = """\
Analyze the following insurance claim for fraud indicators:

CLAIM SUMMARY:
- Claim Type         : {claim_type}
- Amount Claimed     : Rs {amount:,.2f}
- Hospital           : {hospital_name}
- Diagnosis          : {diagnosis}
- Admission Date     : {admission_date}
- Policy Inception   : {policy_inception_date}
- Days Since Policy  : {days_since_inception} days
- Is Emergency       : {is_emergency}

CLAIM HISTORY (same patient, past 12 months):
{claim_history}

DOCUMENT ANALYSIS:
{document_anomalies}

VALIDATION FLAGS:
{validation_flags}

EXTRACTED ENTITIES:
{extracted_summary}

Assess the fraud risk and return the JSON object."""


def build_fraud_detection_user_message(
    claim_type: str,
    amount: float,
    hospital_name: str,
    diagnosis: str,
    admission_date: str,
    policy_inception_date: str,
    days_since_inception: int,
    is_emergency: bool,
    claim_history: list[dict],
    document_anomalies: list[str],
    validation_flags: list[str],
    extracted_summary: str,
) -> str:
    """Build the user message for the Fraud Detection Agent."""
    history_str = "\n".join(
        f"- {c.get('claim_type', '?')} | Rs {float(c.get('amount') or 0):,.0f} | {c.get('status', '?')} | {c.get('filed_at', '?')[:10]}"
        for c in claim_history[:6]
    ) if claim_history else "No prior claims in the last 12 months."

    return FRAUD_DETECTION_USER_TEMPLATE.format(
        claim_type=claim_type or "General",
        amount=float(amount or 0.0),
        hospital_name=hospital_name or "Not specified",
        diagnosis=diagnosis or "Not specified",
        admission_date=admission_date or "Not specified",
        policy_inception_date=policy_inception_date or "Unknown",
        days_since_inception=days_since_inception,
        is_emergency="Yes — Emergency" if is_emergency else "No — Planned",
        claim_history=history_str,
        document_anomalies="\n".join(f"- {a}" for a in document_anomalies) if document_anomalies else "None detected",
        validation_flags="\n".join(f"- {f}" for f in validation_flags) if validation_flags else "None",
        extracted_summary=extracted_summary[:600] if extracted_summary else "Not available",
    )


def build_fraud_system_prompt(fraud_pattern_context: str = "") -> str:
    """Build the complete Fraud Detection system prompt with retrieved fraud patterns."""
    return FRAUD_DETECTION_SYSTEM.format(
        fraud_pattern_context=(
            f"\n=== RETRIEVED FRAUD PATTERN KNOWLEDGE ===\n{fraud_pattern_context.strip()}\n========================================="
            if fraud_pattern_context else ""
        )
    )


# ══════════════════════════════════════════════════════════════════════════════
#  RELEVANCY SCORE GENERATOR (dual-LLM verification for insurance)
# ══════════════════════════════════════════════════════════════════════════════

RELEVANCY_VERIFICATION_SYSTEM = """\
You are a senior insurance claims relevancy verification AI for MediGraph.

Your role is to independently assess how relevant and legitimate an insurance claim is
based on the policy context, claim details, and validation results.

RELEVANCY DIMENSIONS:
1. Medical Necessity   : Is the treatment medically necessary for the stated diagnosis?
2. Policy Alignment    : Does the claim fall within covered benefits?
3. Amount Reasonableness: Is the claimed amount reasonable for the treatment type?
4. Document Completeness: Are submitted documents sufficient and consistent?
5. Clinical Coherence  : Do the diagnosis, treatment, and duration make clinical sense?

SCORING GUIDE (0-100):
- 90-100: Clearly valid claim, straightforward approval
- 80-89 : Valid claim, minor review recommended
- 70-79 : Mostly valid, some concerns, manual review suggested
- 50-69 : Significant concerns, detailed review required before approval
- 30-49 : Major inconsistencies, likely requires investigation
- 0-29  : Claim appears fraudulent or invalid, reject and investigate

ROUTING GUIDE:
- "auto_approve"  : relevancy >= 80, no fraud flags, no exclusions
- "manual_review" : relevancy 50-79, or moderate fraud risk, or minor exclusion concerns
- "reject"        : relevancy < 50, or high fraud risk, or clear policy exclusion applies

You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "relevancy_score": <float 0 to 100>,
  "medical_necessity_score": <float 0 to 100>,
  "policy_alignment_score": <float 0 to 100>,
  "amount_reasonableness_score": <float 0 to 100>,
  "document_completeness_score": <float 0 to 100>,
  "clinical_coherence_score": <float 0 to 100>,
  "reasoning": "<2-3 sentence independent assessment of claim legitimacy>",
  "suggested_routing": "<auto_approve|manual_review|reject>",
  "key_concern": "<single most significant concern, or 'None' if clean>",
  "agrees_with_validation": <true|false>
}"""

RELEVANCY_VERIFICATION_USER_TEMPLATE = """\
Please verify the relevancy of this insurance claim:

CLAIM DETAILS:
- Type            : {claim_type}
- Diagnosis       : {diagnosis}
- Hospital        : {hospital_name}
- Duration        : {duration_days} days
- Claimed Amount  : Rs {amount:,.2f}
- Net Payable     : Rs {net_payable:,.2f}
- Is Emergency    : {is_emergency}

VALIDATION RESULTS:
- Coverage Confirmed : {coverage_confirmed}
- Exclusions Found   : {exclusions}
- Validation Passed  : {validation_passed}
- Deductible Applied : Rs {deductible:,.2f}

FRAUD ASSESSMENT:
- Fraud Score  : {fraud_score:.2f} / 1.0
- Fraud Risk   : {fraud_risk}
- Fraud Flags  : {fraud_flags}

POLICY CONTEXT SUMMARY:
{policy_summary}

PATIENT CLAIM HISTORY:
{claim_history}

Provide your independent relevancy assessment as a JSON object."""


def build_relevancy_user_message(
    claim_type: str,
    diagnosis: str,
    hospital_name: str,
    duration_days: int,
    amount: float,
    net_payable: float,
    is_emergency: bool,
    coverage_confirmed: bool,
    exclusions: list[str],
    validation_passed: bool,
    deductible: float,
    fraud_score: float,
    fraud_risk: str,
    fraud_flags: list[str],
    policy_summary: str,
    claim_history: str,
) -> str:
    """Build the user message for the Relevancy Score Verification Agent."""
    return RELEVANCY_VERIFICATION_USER_TEMPLATE.format(
        claim_type=claim_type or "General",
        diagnosis=diagnosis or "Not specified",
        hospital_name=hospital_name or "Not specified",
        duration_days=duration_days,
        amount=float(amount or 0.0),
        net_payable=float(net_payable or 0.0),
        is_emergency="Yes" if is_emergency else "No",
        coverage_confirmed="Yes" if coverage_confirmed else "No",
        exclusions=", ".join(exclusions) if exclusions else "None",
        validation_passed="Yes" if validation_passed else "No — see errors",
        deductible=float(deductible or 0.0),
        fraud_score=float(fraud_score or 0.0),
        fraud_risk=fraud_risk or "Low",
        fraud_flags=", ".join(fraud_flags) if fraud_flags else "None detected",
        policy_summary=policy_summary[:600] if policy_summary else "Not available",
        claim_history=claim_history[:300] if claim_history else "No prior claims",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  INSURANCE POLICY RETRIEVAL — CONTEXT FORMATTER
# ══════════════════════════════════════════════════════════════════════════════

def format_policy_context_block(
    policy_chunks: list[dict],
    claim_type: str,
    max_chars_per_chunk: int = 600,
    max_chunks: int = 6,
) -> str:
    """
    Format retrieved insurance policy chunks into a prompt-ready context block
    for injection into the Claims Validation Agent system prompt.
    """
    if not policy_chunks:
        return (
            f"=== INSURANCE POLICY CONTEXT: {claim_type.upper()} ===\n"
            "No relevant policy clauses retrieved.\n"
            "=================================================="
        )

    clause_type_labels = {
        "coverage":      "COVERAGE",
        "exclusion":     "EXCLUSIONS",
        "reimbursement": "REIMBURSEMENT RULES",
        "preauth":       "PRE-AUTHORIZATION",
        "limit":         "COVERAGE LIMITS",
        "waiting_period": "WAITING PERIODS",
        "fraud":         "FRAUD INDICATORS",
        "definition":    "POLICY DEFINITIONS",
    }

    by_type: dict[str, list[dict]] = {}
    for chunk in policy_chunks[:max_chunks]:
        ct = chunk.get("clause_type") or chunk.get("metadata", {}).get("clause_type", "general")
        by_type.setdefault(ct, []).append(chunk)

    lines = [f"=== INSURANCE POLICY CONTEXT: {claim_type.upper()} ==="]
    priority_order = ["coverage", "exclusion", "limit", "reimbursement", "preauth", "waiting_period", "fraud", "definition"]

    for ct in priority_order:
        chunks_for_type = by_type.get(ct, [])
        if not chunks_for_type:
            continue
        label = clause_type_labels.get(ct, ct.upper())
        lines.append(f"\n── {label} ──")
        for chunk in chunks_for_type[:2]:
            content = chunk.get("content") or chunk.get("document", "")
            text = content.strip()
            if len(text) > max_chars_per_chunk:
                text = text[:max_chars_per_chunk] + "…"
            sim = chunk.get("similarity", 0)
            policy = chunk.get("policy_name") or chunk.get("metadata", {}).get("policy_name", "Policy")
            section = chunk.get("section") or chunk.get("metadata", {}).get("section", "")
            lines.append(f"  {text}")
            lines.append(f"  [Relevance: {sim:.0%} | Policy: {policy} | Section: {section}]")

    lines.append("=" * 50)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  CLAIMS SUMMARY FOR HUMAN VERIFICATION PACKAGE
# ══════════════════════════════════════════════════════════════════════════════

def build_claim_review_summary(
    claim_id: str,
    claim_type: str,
    amount: float,
    net_payable: float,
    diagnosis: str,
    hospital_name: str,
    groq_relevancy: float,
    cohere_relevancy: float,
    final_relevancy: float,
    fraud_risk: str,
    fraud_score: float,
    fraud_flags: list[str],
    exclusions: list[str],
    validation_errors: list[str],
    review_reason: str,
) -> str:
    """
    Build a human-readable claim review summary for the Doctor/Admin Approval panel.
    Used by the Human Verification Agent in insurance workflows.
    """
    risk_icon = {"Low": "🟢", "Medium": "🟡", "High": "🔴", "Very High": "🚨"}.get(fraud_risk, "⚪")

    lines = [
        f"{'=' * 60}",
        f"  INSURANCE CLAIM REVIEW — {claim_id}",
        f"{'=' * 60}",
        f"Review Reason   : {review_reason}",
        "",
        "── CLAIM OVERVIEW ──────────────────────────────────",
        f"  Type           : {claim_type}",
        f"  Diagnosis      : {diagnosis}",
        f"  Hospital       : {hospital_name}",
        f"  Claimed Amount : ₹{float(amount or 0):,.2f}",
        f"  Net Payable    : ₹{float(net_payable or 0):,.2f}",
        "",
        "── RELEVANCY SCORES ────────────────────────────────",
        f"  Groq Relevancy   : {float(groq_relevancy or 0):.1f}%",
        f"  Cohere Relevancy : {float(cohere_relevancy or 0):.1f}%",
        f"  Final Relevancy  : {float(final_relevancy or 0):.1f}%",
        "",
        f"── FRAUD ASSESSMENT {risk_icon} ──────────────────────────",
        f"  Fraud Risk  : {fraud_risk}",
        f"  Fraud Score : {float(fraud_score or 0):.2f} / 1.0",
    ]

    if fraud_flags:
        lines.append("  Fraud Flags :")
        for flag in fraud_flags[:5]:
            lines.append(f"    ⚠ {flag}")

    if exclusions:
        lines.append("\n── EXCLUSIONS FOUND ────────────────────────────────")
        for excl in exclusions[:3]:
            lines.append(f"  ✗ {excl}")

    if validation_errors:
        lines.append("\n── VALIDATION ERRORS ───────────────────────────────")
        for err in validation_errors[:3]:
            lines.append(f"  ✗ {err}")

    lines.append(f"\n{'=' * 60}")
    return "\n".join(lines)

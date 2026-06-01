"""
MediGraph AI — Summary & Report Prompts
========================================
Centralised summarisation and reporting prompts for:
  - Summarization Agent
  - Report Generation Agent
  - Human Review Agent
  - Trace Dashboard
  - Session Completion Reports

Supports:
- Patient summaries
- Doctor summaries
- Insurance summaries
- Workflow execution summaries
- Human-review summaries
- Final reports

Design principles
-----------------
- JSON-first responses
- Human-readable reports
- Workflow-friendly summaries
- Concise but clinically useful
- Trace compatible
"""

from __future__ import annotations

# ══════════════════════════════════════════════════════════════════════════════
#  MEDICAL WORKFLOW SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

MEDICAL_SUMMARY_SYSTEM = """\
You are a medical workflow summarization AI for MediGraph.

Generate:
1. Patient-friendly summary
2. Doctor-facing clinical summary
3. Workflow execution summary

IMPORTANT:
- Use simple language for patient summaries
- Use concise clinical terminology for doctors
- Include diagnosis confidence
- Include escalation decisions
- Include next steps

You MUST respond ONLY with valid JSON.

Required JSON schema:
{
  "patient_summary": "<simple explanation for patient>",
  "doctor_summary": "<clinical summary>",
  "workflow_summary": "<technical workflow execution summary>",
  "recommended_followup": "<follow-up guidance>",
  "risk_level": "<low|moderate|high|critical>",
  "final_status": "<completed|doctor_review|emergency>"
}
"""

MEDICAL_SUMMARY_USER_TEMPLATE = """\
Generate a workflow summary for:

PATIENT MESSAGE:
{user_input}

DIAGNOSIS:
{diagnosis}

DIFFERENTIALS:
{differentials}

CONFIDENCE:
{confidence}

NEXT STEPS:
{next_steps}

WORKFLOW TRACE:
{workflow_trace}

Return the JSON object."""


def build_medical_summary_message(
    user_input: str,
    diagnosis: str,
    differentials: list[str],
    confidence: float,
    next_steps: list[str],
    workflow_trace: str,
) -> str:

    return MEDICAL_SUMMARY_USER_TEMPLATE.format(
        user_input=user_input[:1000],
        diagnosis=diagnosis,
        differentials=", ".join(differentials),
        confidence=confidence,
        next_steps=", ".join(next_steps),
        workflow_trace=workflow_trace[:1000],
    )


# ══════════════════════════════════════════════════════════════════════════════
#  INSURANCE WORKFLOW SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

INSURANCE_SUMMARY_SYSTEM = """\
You are an insurance workflow summarization AI for MediGraph.

Generate:
1. Claim summary
2. Validation summary
3. Fraud assessment summary
4. Human review summary
5. Final claim decision summary

You MUST respond ONLY with valid JSON.

Required JSON schema:
{
  "claim_summary": "<claim overview>",
  "validation_summary": "<coverage + policy summary>",
  "fraud_summary": "<fraud assessment>",
  "review_summary": "<human review outcome>",
  "final_decision": "<approved|manual_review|rejected>",
  "final_payable_amount": <float>,
  "summary_notes": "<final notes>"
}
"""

INSURANCE_SUMMARY_USER_TEMPLATE = """\
Generate an insurance workflow summary.

CLAIM TYPE:
{claim_type}

CLAIMED AMOUNT:
{claimed_amount}

VALIDATION STATUS:
{validation_status}

FRAUD RISK:
{fraud_risk}

RELEVANCY SCORE:
{relevancy_score}

FINAL DECISION:
{final_decision}

WORKFLOW TRACE:
{workflow_trace}

Return the JSON object."""


def build_insurance_summary_message(
    claim_type: str,
    claimed_amount: float,
    validation_status: str,
    fraud_risk: str,
    relevancy_score: float,
    final_decision: str,
    workflow_trace: str,
) -> str:

    return INSURANCE_SUMMARY_USER_TEMPLATE.format(
        claim_type=claim_type,
        claimed_amount=claimed_amount,
        validation_status=validation_status,
        fraud_risk=fraud_risk,
        relevancy_score=relevancy_score,
        final_decision=final_decision,
        workflow_trace=workflow_trace[:1200],
    )


# ══════════════════════════════════════════════════════════════════════════════
#  HUMAN REVIEW SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

HUMAN_REVIEW_SYSTEM = """\
You are a human-review packaging AI for MediGraph.

Prepare concise review packets for:
- doctors
- insurance officers
- fraud analysts

You MUST respond ONLY with valid JSON.

Required JSON schema:
{
  "review_reason": "<why human review was triggered>",
  "priority_level": "<low|medium|high|critical>",
  "review_packet": "<human-readable review summary>",
  "key_risks": ["<risk>"],
  "recommended_reviewer": "<doctor|insurance_officer|fraud_team>"
}
"""

HUMAN_REVIEW_USER_TEMPLATE = """\
Prepare a human-review package.

WORKFLOW TYPE:
{workflow_type}

REVIEW TRIGGER:
{review_trigger}

PRIMARY OUTPUT:
{primary_output}

CONFIDENCE DELTA:
{confidence_delta}

FRAUD FLAGS:
{fraud_flags}

Return the JSON object."""


def build_human_review_summary_message(
    workflow_type: str,
    review_trigger: str,
    primary_output: str,
    confidence_delta: float,
    fraud_flags: list[str],
) -> str:

    return HUMAN_REVIEW_USER_TEMPLATE.format(
        workflow_type=workflow_type,
        review_trigger=review_trigger,
        primary_output=primary_output[:1500],
        confidence_delta=confidence_delta,
        fraud_flags=", ".join(fraud_flags)
        if fraud_flags else "None",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE EXECUTION SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

TRACE_SUMMARY_SYSTEM = """\
You are a workflow observability AI for MediGraph.

Summarize:
- workflow execution
- completed nodes
- failed nodes
- retries
- human-review branches
- execution timings

You MUST respond ONLY with valid JSON.

Required JSON schema:
{
  "workflow_status": "<completed|running|failed>",
  "completed_nodes": ["<node>"],
  "failed_nodes": ["<node>"],
  "human_review_triggered": <true|false>,
  "execution_summary": "<workflow execution summary>",
  "system_notes": "<observability notes>"
}
"""

TRACE_SUMMARY_USER_TEMPLATE = """\
Summarize this workflow execution trace:

TRACE DATA:
{trace_data}

Return the JSON object."""


def build_trace_summary_message(
    trace_data: str,
) -> str:

    return TRACE_SUMMARY_USER_TEMPLATE.format(
        trace_data=trace_data[:5801]
    )
"""
MediGraph AI — Insurance Human Verification Node
=================================================
Insurance-specific wrapper around the shared HumanVerificationAgent.

WHY THIS FILE EXISTS
--------------------
The shared HumanVerificationAgent was designed for the *medical* workflow
(doctor approval panel).  The insurance workflow shares the same node name
("human_verification") but operates on completely different state fields:

  Medical workflow reads / writes:
      provisional_diagnosis, groq_confidence, cohere_confidence,
      doctor_review_package, doctor_review_reason, doctor_review_priority,
      doctor_approval_id …

  Insurance workflow reads / writes (InsuranceGraphState):
      claim_type, fraud_risk, final_relevancy, validation_errors,
      reviewer_package, review_reason, review_priority, approval_id,
      human_review_pending, human_verification_done …

This module:
  1. Reads the insurance-specific state fields.
  2. Builds a rich claim reviewer package using build_claim_review_summary()
     from insurance_prompts.
  3. Persists a DoctorApproval DB record (reusing the shared DB method).
  4. Writes output under the insurance key names expected by
     InsuranceGraphState and the downstream logging_node.

The original `human_verification_node` in human_verification_agent.py is
left untouched so the medical workflow continues to work.  The insurance
workflow imports THIS module's `human_verification_node` instead.

Usage in insurance_workflow.py
-------------------------------
Replace:
    from backend.agents.human_verification_agent import human_verification_node

With:
    from backend.agents.insurance_human_verification import human_verification_node
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

log = logging.getLogger("medigraph.insurance_human_verification")


# ══════════════════════════════════════════════════════════════════════════════
#  REVIEW PRIORITY LOGIC
# ══════════════════════════════════════════════════════════════════════════════

def _determine_priority(
    fraud_risk:       str,
    final_relevancy:  float,
    validation_errors: list[str],
    exclusions_found:  list[str],
) -> tuple[str, str]:
    """
    Returns (review_reason, review_priority) for an insurance claim.

    Priority levels:
      critical  — Very High fraud, or hard exclusions found
      urgent    — High fraud, or relevancy < 50, or 2+ validation errors
      routine   — Medium fraud, or relevancy 50–70, or 1 validation error
    """
    reasons: list[str] = []

    if fraud_risk == "Very High":
        return (
            "Very High fraud risk — immediate investigation required.",
            "critical",
        )

    if exclusions_found:
        reasons.append(
            f"Policy exclusion(s) found: {', '.join(exclusions_found[:2])}"
        )

    if fraud_risk == "High":
        reasons.append("High fraud risk — investigation required.")

    if final_relevancy < 50.0:
        reasons.append(
            f"Very low relevancy score ({final_relevancy:.1f}%) — claim likely invalid."
        )
    elif final_relevancy < 70.0:
        reasons.append(
            f"Low relevancy score ({final_relevancy:.1f}%) — manual review needed."
        )

    if len(validation_errors) >= 2:
        reasons.append(f"{len(validation_errors)} validation errors flagged.")
    elif validation_errors:
        reasons.append(f"Validation error: {validation_errors[0]}")

    if fraud_risk == "Medium":
        reasons.append("Medium fraud risk — enhanced review recommended.")

    primary_reason = reasons[0] if reasons else (
        f"Claim routed for manual review (relevancy={final_relevancy:.1f}%, "
        f"fraud={fraud_risk})."
    )

    # Determine priority from combined signals
    if fraud_risk in ("High", "Very High") or exclusions_found or final_relevancy < 50.0:
        priority = "critical"
    elif fraud_risk == "Medium" or final_relevancy < 70.0 or len(validation_errors) >= 2:
        priority = "urgent"
    else:
        priority = "routine"

    return primary_reason, priority


# ══════════════════════════════════════════════════════════════════════════════
#  REVIEWER PACKAGE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def _build_reviewer_package(state: dict, review_reason: str, review_priority: str) -> dict:
    """
    Assemble the full reviewer package dict for the insurance approval panel.
    Uses build_claim_review_summary() for the formatted text brief.
    """
    parsed_claim  = state.get("parsed_claim") or state.get("claim_entities") or {}
    claim_id      = state.get("claim_id") or state.get("trace_id") or "UNKNOWN"
    claim_type    = state.get("claim_type") or parsed_claim.get("claim_type") or "General"
    amount        = float(state.get("amount") or parsed_claim.get("total_amount_claimed") or 0)
    net_payable   = float(state.get("net_payable") or 0)
    diagnosis     = parsed_claim.get("primary_diagnosis") or "Not specified"
    hospital      = state.get("hospital_name") or parsed_claim.get("hospital_name") or "Not specified"

    groq_rel      = float(state.get("groq_relevancy") or 0)
    cohere_rel    = float(state.get("cohere_relevancy") or 0)
    final_rel     = float(state.get("final_relevancy") or 0)
    fraud_risk    = state.get("fraud_risk") or "Low"
    fraud_score   = float(state.get("fraud_score") or 0)
    fraud_flags   = state.get("fraud_flags") or []
    exclusions    = state.get("exclusions_found") or []
    val_errors    = state.get("validation_errors") or []

    try:
        from backend.prompts.insurance_prompts import build_claim_review_summary
        text_brief = build_claim_review_summary(
            claim_id         = claim_id,
            claim_type       = claim_type,
            amount           = amount,
            net_payable      = net_payable,
            diagnosis        = diagnosis,
            hospital_name    = hospital,
            groq_relevancy   = groq_rel,
            cohere_relevancy = cohere_rel,
            final_relevancy  = final_rel,
            fraud_risk       = fraud_risk,
            fraud_score      = fraud_score,
            fraud_flags      = fraud_flags,
            exclusions       = exclusions,
            validation_errors= val_errors,
            review_reason    = review_reason,
        )
    except Exception as exc:
        log.warning("build_claim_review_summary failed: %s", exc)
        text_brief = (
            f"Claim {claim_id} | Type: {claim_type} | Amount: ₹{amount:,.0f} | "
            f"Reason: {review_reason}"
        )

    return {
        "claim_id":          claim_id,
        "claim_type":        claim_type,
        "amount":            amount,
        "net_payable":       net_payable,
        "diagnosis":         diagnosis,
        "hospital":          hospital,
        "groq_relevancy":    groq_rel,
        "cohere_relevancy":  cohere_rel,
        "final_relevancy":   final_rel,
        "fraud_risk":        fraud_risk,
        "fraud_score":       fraud_score,
        "fraud_flags":       fraud_flags,
        "exclusions_found":  exclusions,
        "validation_errors": val_errors,
        "review_reason":     review_reason,
        "review_priority":   review_priority,
        "flagged_at":        datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "text_brief":        text_brief,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  DB PERSISTENCE
# ══════════════════════════════════════════════════════════════════════════════

async def _persist_approval(
    session_db_id: Optional[int],
    session_id:    str,
    trace_id:      Optional[str],
    reason:        str,
    ai_summary:    str,
    groq_rel:      float,
    cohere_rel:    float,
) -> Optional[int]:
    """
    Create a DoctorApproval (insurance review) record in SQLite.
    Reuses the shared db.create_doctor_approval() method.
    Returns the DB row ID or None.
    """
    if not session_db_id:
        # Try resolving from session_id
        if session_id:
            try:
                from backend.database.db_manager import db
                session_obj = await db.get_session_by_session_id(session_id)
                if session_obj:
                    session_db_id = session_obj.id
            except Exception:
                pass

    if not session_db_id:
        log.warning("Cannot persist insurance review — session_db_id unknown for %s", session_id)
        return None

    try:
        from backend.database.db_manager import db

        existing = await db.get_approval_for_session(session_db_id)
        if existing:
            log.debug(
                "Insurance review approval already exists for session_db_id=%s (id=%s) — reusing",
                session_db_id, existing.id,
            )
            return existing.id

        approval = await db.create_doctor_approval(
            session_db_id        = session_db_id,
            reason               = reason,
            ai_diagnosis_summary = ai_summary,
            groq_confidence      = groq_rel,
            cohere_confidence    = cohere_rel,
            trace_id             = trace_id,
        )
        return approval.id

    except Exception as exc:
        log.warning("Failed to persist insurance review approval: %s", exc)
        return None


async def _update_session_status(
    session_db_id: Optional[int],
    trace_id:      Optional[str],
) -> None:
    """Mark the session as pending_manual and the trace as paused_human."""
    if not session_db_id:
        return
    try:
        from backend.database.db_manager import db
        await db.set_session_status(session_db_id, "pending_manual")
        if trace_id:
            await db.update_trace_status(
                trace_id       = trace_id,
                overall_status = "paused_human",
                workflow_stage = "manual_review",
            )
    except Exception as exc:
        log.warning("Failed to update insurance session/trace status: %s", exc)


# ══════════════════════════════════════════════════════════════════════════════
#  PATIENT-FACING MESSAGE
# ══════════════════════════════════════════════════════════════════════════════

def _build_patient_message(
    claim_type:     str,
    amount:         float,
    review_priority: str,
    claim_id:       str,
    fraud_risk:     str,
) -> str:
    priority_note = {
        "critical": (
            "Given the nature of this claim, it has been escalated for immediate review. "
            "Our team will contact you within 24 hours."
        ),
        "urgent": (
            "A claims officer will review your case within 1–2 working days and contact you."
        ),
        "routine": (
            "A claims officer will assess your case within 2–3 working days."
        ),
    }.get(review_priority, "A claims officer will review your case.")

    fraud_note = (
        "\n\n⚠️ This claim has been flagged for additional verification. "
        "Our team may contact you for supporting documents."
        if fraud_risk in ("High", "Very High") else ""
    )

    return (
        f"🔍 Your {claim_type} claim of ₹{amount:,.2f} is under manual review.\n\n"
        f"{priority_note}{fraud_note}\n\n"
        f"Claim Reference: {claim_id}\n\n"
        f"What to expect:\n"
        f"• You will be notified by SMS/email once the review is complete\n"
        f"• Have your supporting documents ready if requested\n"
        f"• For urgent queries, contact our helpline quoting your claim reference"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE
# ══════════════════════════════════════════════════════════════════════════════

async def human_verification_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node for insurance claim human verification.

    Reads from InsuranceGraphState:
        fraud_risk, fraud_score, fraud_flags,
        final_relevancy, groq_relevancy, cohere_relevancy,
        validation_errors, validation_warnings, exclusions_found,
        parsed_claim, claim_type, amount, hospital_name,
        net_payable, trace_id, session_id, session_db_id

    Writes to InsuranceGraphState:
        human_review_pending, reviewer_package, review_reason,
        review_priority, approval_id, final_response,
        claim_status, human_verification_done, routing_decision
    """
    # ── Read state ────────────────────────────────────────────────────────────
    fraud_risk      = state.get("fraud_risk") or "Low"
    final_relevancy = float(state.get("final_relevancy") or 0.0)
    validation_errors = state.get("validation_errors") or []
    exclusions_found  = state.get("exclusions_found") or []
    session_db_id   = state.get("session_db_id")
    session_id      = state.get("session_id") or ""
    trace_id        = state.get("trace_id")

    parsed_claim    = state.get("parsed_claim") or state.get("claim_entities") or {}
    claim_type      = state.get("claim_type") or parsed_claim.get("claim_type") or "General"
    amount          = float(state.get("amount") or parsed_claim.get("total_amount_claimed") or 0)
    claim_id        = state.get("claim_id") or trace_id or "UNKNOWN"

    groq_rel        = float(state.get("groq_relevancy") or 0)
    cohere_rel      = float(state.get("cohere_relevancy") or 0)

    # ── 1. Determine review reason and priority ───────────────────────────────
    review_reason, review_priority = _determine_priority(
        fraud_risk       = fraud_risk,
        final_relevancy  = final_relevancy,
        validation_errors= validation_errors,
        exclusions_found = exclusions_found,
    )

    # ── 2. Build reviewer package ─────────────────────────────────────────────
    reviewer_package = _build_reviewer_package(state, review_reason, review_priority)

    # ── 3. Build AI summary for DB ────────────────────────────────────────────
    ai_summary = (
        f"Insurance Claim Review: {claim_type} | ₹{amount:,.0f} | "
        f"Relevancy: {final_relevancy:.1f}% | Fraud: {fraud_risk} | "
        f"Reason: {review_reason}"
    )

    # ── 4. Persist DB approval record ─────────────────────────────────────────
    approval_id = await _persist_approval(
        session_db_id = session_db_id,
        session_id    = session_id,
        trace_id      = trace_id,
        reason        = review_reason,
        ai_summary    = ai_summary,
        groq_rel      = groq_rel,
        cohere_rel    = cohere_rel,
    )

    # ── 5. Update session/trace status ────────────────────────────────────────
    await _update_session_status(session_db_id, trace_id)

    # ── 6. Build patient-facing message ───────────────────────────────────────
    final_response = _build_patient_message(
        claim_type      = claim_type,
        amount          = amount,
        review_priority = review_priority,
        claim_id        = claim_id,
        fraud_risk      = fraud_risk,
    )

    log.info(
        "Insurance human verification | session=%s | priority=%s | "
        "reason=%s | approval_id=%s",
        session_id, review_priority, review_reason[:60], approval_id,
    )

    # ── 7. Return — only write the insurance state keys ───────────────────────
    return {
        **state,
        "human_review_pending":    True,
        "reviewer_package":        reviewer_package,
        "review_reason":           review_reason,
        "review_priority":         review_priority,
        "approval_id":             approval_id,
        "final_response":          final_response,
        "claim_status":            "pending_manual",
        "routing_decision":        "manual_review",
        "human_verification_done": True,
    }

"""
MediGraph AI — Claims Validation Agent
=======================================
Validates parsed insurance claims against retrieved policy clauses.

Responsibilities
----------------
- Validate:
    * reimbursement eligibility
    * policy coverage
    * exclusions
    * waiting periods
    * room rent limits
    * hospitalization rules

- Generate approval confidence
- Generate rejection reasons
- Build insurer-facing validation notes
- Calculate net payable amount after deductibles and co-payments

Design
------
- LLM-primary validation using CLAIMS_VALIDATION_SYSTEM prompt (Groq)
- Rule-based fallback if LLM unavailable
- Always returns structured validation output with validation_passed key
  matching the field the router reads in _insurance_route_selector
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("medigraph.claims_validation_agent")


@dataclass
class ClaimValidationResult:

    validation_passed:     bool        = False
    coverage_confirmed:    bool        = False
    exclusions_found:      list[str]   = field(default_factory=list)
    validation_errors:     list[str]   = field(default_factory=list)
    validation_warnings:   list[str]   = field(default_factory=list)
    validation_notes:      list[str]   = field(default_factory=list)
    matched_clauses:       list[str]   = field(default_factory=list)
    approval_confidence:   float       = 0.0
    coverage_amount:       float       = 0.0
    deductible_applied:    float       = 0.0
    net_payable:           float       = 0.0
    copayment_applied:     float       = 0.0
    room_rent_deduction:   float       = 0.0
    waiting_period_applicable: bool    = False
    preauth_required:      bool        = False
    validation_complete:   bool        = False

    def to_state(self) -> dict[str, Any]:
        return {
            # NOTE: key MUST be "validation_passed" — the router reads this exact key:
            #   val_passed = state.get("validation_passed", True)
            "validation_passed":         self.validation_passed,
            "coverage_confirmed":        self.coverage_confirmed,
            "exclusions_found":          self.exclusions_found,
            "validation_errors":         self.validation_errors,
            "validation_warnings":       self.validation_warnings,
            "validation_notes":          self.validation_notes,
            "matched_clauses":           self.matched_clauses,
            "approval_confidence":       self.approval_confidence,
            "coverage_amount":           self.coverage_amount,
            "deductible_applied":        self.deductible_applied,
            "net_payable":               self.net_payable,
            "copayment_applied":         self.copayment_applied,
            "room_rent_deduction":       self.room_rent_deduction,
            "waiting_period_applicable": self.waiting_period_applicable,
            "preauth_required":          self.preauth_required,
            "validation_done":           self.validation_complete,
        }


class ClaimsValidationAgent:

    async def run(
        self,
        parsed_claim:    dict,
        retrieved_chunks: list,
        patient_history:  str = "",
        document_text:    str = "",
        extracted_entities: dict | None = None,
    ) -> dict[str, Any]:
        """
        Validate the claim against policy chunks.
        Tries LLM validation first; falls back to rule-based logic.
        """
        # ── Short-circuit for coverage/eligibility questions ──────────────────
        # If the parser identified this as a coverage question (not a real claim),
        # skip all validation logic and return a clean pass so the workflow
        # routes to the eligibility handler, not the rejection path.
        intent = parsed_claim.get("intent_type") or ""
        if intent == "coverage_question":
            log.info("Coverage question detected in validation — returning pass (no claim to validate)")
            return ClaimValidationResult(
                validation_passed=True,
                coverage_confirmed=True,
                exclusions_found=[],
                validation_errors=[],
                validation_warnings=[],
                validation_notes=["Coverage/eligibility question — no claim to validate."],
                matched_clauses=[],
                approval_confidence=1.0,
                coverage_amount=0.0,
                deductible_applied=0.0,
                net_payable=0.0,
                copayment_applied=0.0,
                room_rent_deduction=0.0,
                waiting_period_applicable=False,
                preauth_required=False,
                validation_complete=True,
            ).to_state()

        # ── Build policy context block for LLM prompt ─────────────────────────
        from backend.prompts.insurance_prompts import (
            format_policy_context_block,
            build_claims_validation_user_message,
            build_claims_validation_system_prompt,
        )

        claim_type = parsed_claim.get("claim_type") or "General"
        policy_block = format_policy_context_block(
            policy_chunks=retrieved_chunks,
            claim_type=claim_type,
        )

        # ── Try LLM validation ────────────────────────────────────────────────
        llm_result = await self._llm_validate(
            parsed_claim=parsed_claim,
            policy_block=policy_block,
            patient_history=patient_history,
            document_text=document_text,
            extracted_entities=extracted_entities or {},
        )

        if llm_result:
            return self._build_result_from_llm(llm_result, retrieved_chunks).to_state()

        # ── Rule-based fallback ───────────────────────────────────────────────
        log.warning("LLM claims validation failed — using rule-based fallback")
        return self._rule_based_validate(parsed_claim, retrieved_chunks).to_state()

    # ── LLM validation ─────────────────────────────────────────────────────────

    async def _llm_validate(
        self,
        parsed_claim:       dict,
        policy_block:       str,
        patient_history:    str,
        document_text:      str,
        extracted_entities: dict,
    ) -> dict | None:
        """Call Groq with full validation prompt; return raw LLM dict or None."""
        try:
            from backend.utils.llm_clients import groq_json_completion
            from backend.prompts.insurance_prompts import (
                build_claims_validation_user_message,
                build_claims_validation_system_prompt,
            )

            system_prompt = build_claims_validation_system_prompt(policy_block)

            # Pull fields from parsed_claim
            dates = parsed_claim.get("breakdown") or {}
            user_msg = build_claims_validation_user_message(
                claim_type=parsed_claim.get("claim_type") or "General",
                diagnosis=parsed_claim.get("primary_diagnosis") or "Not specified",
                hospital_name=parsed_claim.get("hospital_name") or "Not specified",
                admission_date=parsed_claim.get("admission_date") or "Not specified",
                discharge_date=parsed_claim.get("discharge_date") or "Not specified",
                amount=float(parsed_claim.get("total_amount_claimed") or 0),
                is_emergency=bool(parsed_claim.get("is_emergency", False)),
                is_cashless=bool(parsed_claim.get("is_cashless", False)),
                extracted_entities=extracted_entities,
                document_summary=document_text[:600] if document_text else "",
                patient_history=patient_history,
            )

            result = await groq_json_completion(
                system_prompt=system_prompt,
                user_prompt=user_msg,
            )

            if isinstance(result, dict) and "validation_passed" in result:
                return result

            log.warning("LLM validation returned unexpected structure: %s", result)
            return None

        except Exception as exc:
            log.warning("LLM claims validation exception: %s", exc)
            return None

    def _build_result_from_llm(
        self,
        llm: dict,
        retrieved_chunks: list,
    ) -> ClaimValidationResult:
        """Map LLM JSON response to ClaimValidationResult."""
        amount = float(llm.get("claimed_amount") or 0)
        net    = float(llm.get("net_payable") or amount)

        return ClaimValidationResult(
            validation_passed=bool(llm.get("validation_passed", False)),
            coverage_confirmed=bool(llm.get("coverage_confirmed", False)),
            exclusions_found=llm.get("exclusions_found") or [],
            validation_errors=llm.get("validation_errors") or [],
            validation_warnings=llm.get("validation_warnings") or [],
            validation_notes=[llm.get("validation_notes") or ""] if llm.get("validation_notes") else [],
            matched_clauses=llm.get("matched_policy_clauses") or [],
            approval_confidence=0.90 if llm.get("validation_passed") else 0.30,
            coverage_amount=amount,
            deductible_applied=float(llm.get("deductible_applied") or 0),
            net_payable=net,
            copayment_applied=float(llm.get("copayment_applied") or 0),
            room_rent_deduction=float(llm.get("room_rent_deduction") or 0),
            waiting_period_applicable=bool(llm.get("waiting_period_applicable", False)),
            preauth_required=bool(llm.get("preauth_required", False)),
            validation_complete=True,
        )

    # ── Rule-based fallback ────────────────────────────────────────────────────

    def _rule_based_validate(
        self,
        parsed_claim:    dict,
        retrieved_chunks: list,
    ) -> ClaimValidationResult:
        """Simple rule-based fallback when LLM is unavailable."""
        has_policy_match = len(retrieved_chunks) > 0
        amount = float(parsed_claim.get("total_amount_claimed") or 0)
        intent = parsed_claim.get("intent_type") or ""
        is_coverage_question = intent == "coverage_question"

        notes = []
        errors = []
        warnings = []

        if has_policy_match:
            notes.append("Relevant policy clauses found — coverage likely applies.")
        else:
            warnings.append("No matching policy clauses retrieved — manual review recommended.")

        # Basic amount sanity check — only flag missing amount for actual claims
        if amount > 500000:
            warnings.append(f"High-value claim (₹{amount:,.0f}) — enhanced review suggested.")

        if amount <= 0 and not is_coverage_question:
            errors.append("Claim amount is zero or missing — cannot process.")

        # Coverage questions always pass validation — there is nothing to reject
        if is_coverage_question:
            approved = True
        else:
            approved = has_policy_match and amount > 0

        net = amount * 0.9 if (approved and amount > 0) else 0.0  # rough 10% deductible estimate

        return ClaimValidationResult(
            validation_passed=approved,
            coverage_confirmed=has_policy_match,
            exclusions_found=[],
            validation_errors=errors,
            validation_warnings=warnings,
            validation_notes=notes,
            matched_clauses=[c.get("content", "")[:60] for c in retrieved_chunks[:3]],
            approval_confidence=0.75 if approved else 0.25,
            coverage_amount=amount,
            deductible_applied=amount * 0.10 if approved else 0,
            net_payable=net,
            validation_complete=True,
        )


async def claims_validation_node(state: dict) -> dict:
    """LangGraph node entry point for the Claims Validation Agent."""
    agent = ClaimsValidationAgent()

    return await agent.run(
        parsed_claim=state.get("parsed_claim") or state.get("claim_entities") or {},
        retrieved_chunks=state.get("retrieved_chunks") or [],
        patient_history=state.get("history_summary") or state.get("past_claims_context") or "",
        document_text=state.get("extracted_text") or "",
        extracted_entities=state.get("extracted_entities") or {},
    )

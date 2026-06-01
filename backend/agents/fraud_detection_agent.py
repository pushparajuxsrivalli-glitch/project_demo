"""
MediGraph AI — Fraud Detection Agent
=====================================
Runs after Claims Validation Agent.

Responsibilities
----------------
- Detect:
    * duplicate claims
    * abnormal billing
    * suspicious reimbursement patterns
    * inconsistent claim amounts
    * forged billing indicators

- Assign fraud risk score
- Generate fraud explanations
- Route high-risk claims into human review

Design
------
- LLM-primary fraud detection using FRAUD_DETECTION_SYSTEM prompt (Groq)
- RAG-backed fraud pattern retrieval from ChromaDB insurance_policies collection
- Rule-based anomaly fallback if LLM unavailable
- fraud_risk uses title-case strings ("Low" / "Medium" / "High" / "Very High")
  to match the routing logic in insurance_workflow.py:
      fraud_risk in ("High", "Very High")  → manual_review
      fraud_risk == "Very High"            → skip to human_verification immediately
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("medigraph.fraud_detection_agent")


@dataclass
class FraudDetectionResult:

    fraud_score: float = 0.0

    # Must be title-case to match router: "Low" | "Medium" | "High" | "Very High"
    fraud_risk: str = "Low"

    fraud_flags: list[str] = field(default_factory=list)

    fraud_reasoning: str = ""

    requires_human_review: bool = False

    fraud_detection_done: bool = False

    def to_state(self) -> dict[str, Any]:
        return {
            "fraud_score":             self.fraud_score,
            "fraud_risk":              self.fraud_risk,
            "fraud_flags":             self.fraud_flags,
            "fraud_reasoning":         self.fraud_reasoning,
            "requires_human_review":   self.requires_human_review,
            "fraud_done":              self.fraud_detection_done,
            "fraud_detection_done":    self.fraud_detection_done,
        }


class FraudDetectionAgent:

    async def run(
        self,
        parsed_claim:       dict,
        patient_history:    str = "",
        validation_errors:  list[str] | None = None,
        validation_warnings: list[str] | None = None,
        extracted_entities: dict | None = None,
    ) -> dict[str, Any]:
        """
        Analyse a parsed claim for fraud indicators.

        Steps
        -----
        1. Retrieve known fraud patterns from the insurance RAG (ChromaDB).
        2. Call Groq LLM with FRAUD_DETECTION_SYSTEM prompt + retrieved patterns.
        3. If LLM fails, fall back to rule-based heuristics.
        """
        validation_errors   = validation_errors   or []
        validation_warnings = validation_warnings or []
        extracted_entities  = extracted_entities  or {}

        # ── Short-circuit for coverage/eligibility questions ──────────────────
        # Coverage questions are not claims — there is nothing to detect fraud on.
        intent = parsed_claim.get("intent_type") or ""
        if intent == "coverage_question":
            log.info("Coverage question detected in fraud agent — returning Low risk (no claim)")
            from dataclasses import dataclass
            return FraudDetectionResult(
                fraud_score=0.0,
                fraud_risk="Low",
                fraud_flags=[],
                fraud_reasoning="Coverage/eligibility question — no claim submitted, no fraud risk.",
                requires_human_review=False,
            ).to_state()

        # ── 1. Retrieve fraud pattern context from RAG ────────────────────────
        fraud_pattern_context = await self._retrieve_fraud_patterns(
            claim_type=parsed_claim.get("claim_type") or "General",
            claim_description=(
                parsed_claim.get("primary_diagnosis")
                or parsed_claim.get("parser_notes")
                or ""
            ),
            amount=float(parsed_claim.get("total_amount_claimed") or 0),
        )

        # ── 2. Try LLM fraud detection ────────────────────────────────────────
        llm_result = await self._llm_detect(
            parsed_claim            = parsed_claim,
            fraud_pattern_context   = fraud_pattern_context,
            patient_history         = patient_history,
            validation_errors       = validation_errors,
            validation_warnings     = validation_warnings,
            extracted_entities      = extracted_entities,
        )

        if llm_result:
            return self._build_result_from_llm(llm_result).to_state()

        # ── 3. Rule-based fallback ────────────────────────────────────────────
        log.warning("LLM fraud detection failed — using rule-based fallback")
        return self._rule_based_detect(parsed_claim, validation_errors).to_state()

    # ── RAG retrieval ──────────────────────────────────────────────────────────

    async def _retrieve_fraud_patterns(
        self,
        claim_type: str,
        claim_description: str,
        amount: float,
    ) -> str:
        """Retrieve known fraud patterns from ChromaDB; return formatted string."""
        try:
            from backend.rag.insurance_rag import insurance_rag
            result = await insurance_rag.retrieve_fraud_patterns(
                claim_description=claim_description or claim_type,
                claim_type=claim_type,
                amount=amount,
                n_results=4,
            )
            if result.has_results:
                lines = ["=== RETRIEVED FRAUD PATTERN KNOWLEDGE ==="]
                for chunk in result.chunks[:4]:
                    lines.append(f"• {chunk.content[:400]}")
                lines.append("=========================================")
                return "\n".join(lines)
        except Exception as exc:
            log.warning("Fraud pattern RAG retrieval failed: %s", exc)
        return ""

    # ── LLM fraud detection ────────────────────────────────────────────────────

    async def _llm_detect(
        self,
        parsed_claim:           dict,
        fraud_pattern_context:  str,
        patient_history:        str,
        validation_errors:      list[str],
        validation_warnings:    list[str],
        extracted_entities:     dict,
    ) -> dict | None:
        """Call Groq with FRAUD_DETECTION_SYSTEM prompt; return raw LLM dict or None."""
        try:
            from backend.utils.llm_clients import groq_json_completion
            from backend.prompts.insurance_prompts import (
                build_fraud_system_prompt,
                build_fraud_detection_user_message,
            )

            system_prompt = build_fraud_system_prompt(fraud_pattern_context)

            # Extract claim fields
            amount       = float(parsed_claim.get("total_amount_claimed") or 0)
            claim_type   = parsed_claim.get("claim_type") or "General"
            hospital     = parsed_claim.get("hospital_name") or "Not specified"
            diagnosis    = parsed_claim.get("primary_diagnosis") or "Not specified"
            admit_date   = parsed_claim.get("admission_date") or "Not specified"
            is_emergency = bool(parsed_claim.get("is_emergency", False))

            # Build a claim history summary from patient history text
            claim_history = self._extract_claim_history_from_text(patient_history)

            # Document anomalies from validation flags
            document_anomalies = validation_warnings[:5]

            # Extracted summary for context
            import json
            extracted_summary = (
                json.dumps(extracted_entities, default=str)[:400]
                if extracted_entities else ""
            )

            user_msg = build_fraud_detection_user_message(
                claim_type              = claim_type,
                amount                  = amount,
                hospital_name           = hospital,
                diagnosis               = diagnosis,
                admission_date          = admit_date,
                policy_inception_date   = "Unknown",   # not available in basic claim state
                days_since_inception    = 0,
                is_emergency            = is_emergency,
                claim_history           = claim_history,
                document_anomalies      = document_anomalies,
                validation_flags        = validation_errors[:5],
                extracted_summary       = extracted_summary,
            )

            result = await groq_json_completion(
                system_prompt=system_prompt,
                user_prompt=user_msg,
            )

            if isinstance(result, dict) and "fraud_score" in result:
                return result

            log.warning("LLM fraud detection returned unexpected structure: %s", result)
            return None

        except Exception as exc:
            log.warning("LLM fraud detection exception: %s", exc)
            return None

    @staticmethod
    def _extract_claim_history_from_text(patient_history: str) -> list[dict]:
        """
        Try to extract prior claim info from patient history summary text.
        Returns a list of minimal claim dicts for the prompt builder.
        """
        if not patient_history:
            return []
        # If the history mentions prior claims, surface them as a single entry
        # (full parsing would require another LLM call — keep it lightweight here)
        if any(kw in patient_history.lower() for kw in ["claim", "hospital", "admission"]):
            return [{"claim_type": "Prior claim mentioned in history",
                     "amount": 0, "status": "unknown", "filed_at": "unknown"}]
        return []

    def _build_result_from_llm(self, llm: dict) -> FraudDetectionResult:
        """Map LLM JSON response to FraudDetectionResult."""
        raw_risk  = llm.get("fraud_risk", "Low")
        score     = float(llm.get("fraud_score") or 0.0)
        flags     = llm.get("fraud_flags") or []
        reasoning = llm.get("fraud_reasoning") or ""

        # Normalise risk string to title-case ("LOW" → "Low", "VERY HIGH" → "Very High")
        risk = self._normalise_risk(raw_risk)

        return FraudDetectionResult(
            fraud_score            = min(max(score, 0.0), 1.0),
            fraud_risk             = risk,
            fraud_flags            = flags,
            fraud_reasoning        = reasoning,
            requires_human_review  = risk in ("High", "Very High") or score > 0.6,
            fraud_detection_done   = True,
        )

    # ── Rule-based fallback ────────────────────────────────────────────────────

    def _rule_based_detect(
        self,
        parsed_claim:    dict,
        validation_errors: list[str],
    ) -> FraudDetectionResult:
        """
        Lightweight rule-based fraud detection used when LLM is unavailable.
        Mirrors the heuristics described in the FRAUD_DETECTION_SYSTEM prompt.
        """
        amount      = float(parsed_claim.get("total_amount_claimed") or 0)
        amounts     = parsed_claim.get("claim_amounts") or []
        is_emergency = bool(parsed_claim.get("is_emergency", False))
        hospital    = parsed_claim.get("hospital_name") or ""

        score  = 0.05
        flags: list[str] = []

        # Multiple billing entries
        if len(amounts) > 4:
            score += 0.25
            flags.append("Multiple billing entries detected — possible bill splitting.")

        # Very high amount without hospital name
        if amount > 200_000 and not hospital:
            score += 0.20
            flags.append("High-value claim with no hospital name — field investigation recommended.")

        # High-value claim always warrants enhanced review
        if amount > 100_000:
            score += 0.10
            flags.append(f"High-value claim (₹{amount:,.0f}) — mandatory enhanced review.")

        # Emergency on large amount is a known pattern
        if is_emergency and amount > 50_000:
            score += 0.10
            flags.append("Emergency claim with high amount — verify hospital empanelment.")

        # Validation errors increase suspicion
        if len(validation_errors) >= 2:
            score += 0.15
            flags.append(f"{len(validation_errors)} validation errors flagged — review needed.")

        score = min(score, 1.0)

        if score >= 0.75:
            risk = "Very High"
        elif score >= 0.55:
            risk = "High"
        elif score >= 0.30:
            risk = "Medium"
        else:
            risk = "Low"

        return FraudDetectionResult(
            fraud_score           = score,
            fraud_risk            = risk,
            fraud_flags           = flags,
            fraud_reasoning       = "Rule-based fallback assessment — LLM unavailable.",
            requires_human_review = risk in ("High", "Very High"),
            fraud_detection_done  = True,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise_risk(raw: str) -> str:
        """Convert any casing to the title-case strings the router expects."""
        mapping = {
            "low":       "Low",
            "medium":    "Medium",
            "high":      "High",
            "very high": "Very High",
            "veryhigh":  "Very High",
        }
        return mapping.get(raw.strip().lower(), "Low")


async def fraud_detection_node(state: dict) -> dict:
    """LangGraph node entry point for the Fraud Detection Agent."""
    agent = FraudDetectionAgent()

    return await agent.run(
        parsed_claim       = state.get("parsed_claim") or state.get("claim_entities") or {},
        patient_history    = state.get("history_summary") or state.get("past_claims_context") or "",
        validation_errors  = state.get("validation_errors") or [],
        validation_warnings= state.get("validation_warnings") or [],
        extracted_entities = state.get("extracted_entities") or {},
    )

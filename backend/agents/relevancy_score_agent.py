"""
MediGraph AI — Relevancy Score Agent
=====================================
Runs after Fraud Detection Agent.

Responsibilities
----------------
- Call Groq AND Cohere concurrently with RELEVANCY_VERIFICATION_SYSTEM prompt
- Parse relevancy_score (0–100) from each LLM response
- Compute:
    * agreement delta (|groq - cohere|)
    * final_relevancy  (weighted average: 60% Groq, 40% Cohere)
    * relevancy_agreement (True if delta ≤ 15 points)
    * suggested_routing consensus

- Determine routing:
    * auto_approve  : final_relevancy ≥ 80 with agreement
    * manual_review : final_relevancy 50–79 or disagreement
    * reject        : final_relevancy < 50

Design
------
- Dual-LLM consensus scoring (Groq primary, Cohere verification)
- Falls back to a neutral score (65.0 / 65.0) if both LLMs fail so the
  workflow is never blocked — the claim will route to manual_review
- All output keys match InsuranceGraphState and _insurance_route_selector:
    groq_relevancy, cohere_relevancy, final_relevancy, relevancy_delta,
    relevancy_agreement, routing_decision, relevancy_done
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("medigraph.relevancy_score_agent")

# Thresholds matching _insurance_route_selector in insurance_workflow.py
THRESHOLD_AUTO_APPROVE  = 80.0
THRESHOLD_MANUAL_REVIEW = 50.0
AGREEMENT_DELTA_MAX     = 15.0   # points — above this = disagreement

# Fallback scores when both LLMs fail (routes to manual_review)
FALLBACK_SCORE = 65.0


@dataclass
class RelevancyScoreResult:

    groq_score:    float
    cohere_score:  float
    delta:         float
    final_score:   float
    agreement:     bool
    routing:       str
    groq_routing:  str = "manual_review"
    cohere_routing: str = "manual_review"
    reasoning:     str = ""
    done:          bool = True

    def to_state(self) -> dict[str, Any]:
        return {
            "groq_relevancy":     self.groq_score,
            "cohere_relevancy":   self.cohere_score,
            "final_relevancy":    self.final_score,
            "relevancy_delta":    self.delta,
            "relevancy_agreement": self.agreement,
            "routing_decision":   self.routing,
            "relevancy_output": {
                "groq_routing":   self.groq_routing,
                "cohere_routing": self.cohere_routing,
                "reasoning":      self.reasoning,
            },
            "relevancy_done":     self.done,
        }


class RelevancyScoreAgent:

    async def run(self, state: dict) -> dict[str, Any]:
        """
        Run dual-LLM relevancy scoring and compute consensus routing.

        Parameters
        ----------
        state : the full LangGraph InsuranceGraphState dict
        """
        # ── Build the shared user message from available state ────────────────
        user_msg = self._build_user_message(state)
        system_prompt = self._get_system_prompt()

        # ── Fire Groq and Cohere concurrently ─────────────────────────────────
        groq_task   = asyncio.create_task(self._call_groq(system_prompt, user_msg))
        cohere_task = asyncio.create_task(self._call_cohere(system_prompt, user_msg))

        groq_raw, cohere_raw = await asyncio.gather(groq_task, cohere_task)

        # ── Extract scores ────────────────────────────────────────────────────
        groq_score,   groq_routing,   groq_reasoning   = self._extract(groq_raw,   "groq")
        cohere_score, cohere_routing, cohere_reasoning  = self._extract(cohere_raw, "cohere")

        groq_ok   = bool(groq_raw)
        cohere_ok = bool(cohere_raw)

        # ── Compute consensus ─────────────────────────────────────────────────
        delta = abs(groq_score - cohere_score)
        agreement = delta <= AGREEMENT_DELTA_MAX

        # If only one LLM succeeded, use its score alone (no dummy-average).
        # Both failed → FALLBACK_SCORE routes to manual_review (safe default).
        if groq_ok and cohere_ok:
            final_score = round(groq_score * 0.60 + cohere_score * 0.40, 2)
            agreement   = delta <= AGREEMENT_DELTA_MAX
        elif groq_ok:
            final_score = groq_score
            agreement   = True   # single source — treat as self-agreeing
            log.warning("Cohere unavailable — using Groq score only: %.1f", groq_score)
        elif cohere_ok:
            final_score = cohere_score
            agreement   = True
            log.warning("Groq unavailable — using Cohere score only: %.1f", cohere_score)
        else:
            final_score = FALLBACK_SCORE
            agreement   = False
            log.warning("Both LLMs unavailable — using fallback score %.1f → manual_review", FALLBACK_SCORE)

        # ── Determine routing ─────────────────────────────────────────────────
        routing = self._resolve_routing(final_score, agreement, groq_routing, cohere_routing)

        combined_reasoning = (
            f"Groq: {groq_reasoning[:200]}\n"
            f"Cohere: {cohere_reasoning[:200]}"
        ).strip()

        result = RelevancyScoreResult(
            groq_score    = groq_score,
            cohere_score  = cohere_score,
            delta         = round(delta, 2),
            final_score   = final_score,
            agreement     = agreement,
            routing       = routing,
            groq_routing  = groq_routing,
            cohere_routing= cohere_routing,
            reasoning     = combined_reasoning,
            done          = True,
        )

        log.info(
            "Relevancy | groq=%.1f cohere=%.1f final=%.1f delta=%.1f agree=%s routing=%s",
            groq_score, cohere_score, final_score, delta, agreement, routing,
        )

        return result.to_state()

    # ── LLM callers ────────────────────────────────────────────────────────────

    async def _call_groq(self, system_prompt: str, user_msg: str) -> dict:
        try:
            from backend.utils.llm_clients import groq_json_completion
            result = await groq_json_completion(
                system_prompt=system_prompt,
                user_prompt=user_msg,
            )
            if isinstance(result, dict) and "relevancy_score" in result:
                return result
            log.warning("Groq relevancy: unexpected structure %s", result)
            return {}
        except Exception as exc:
            log.warning("Groq relevancy call failed: %s", exc)
            return {}

    async def _call_cohere(self, system_prompt: str, user_msg: str) -> dict:
        try:
            from backend.utils.llm_clients import cohere_json_completion
            result = await cohere_json_completion(
                system_prompt=system_prompt,
                user_prompt=user_msg,
            )
            if isinstance(result, dict) and "relevancy_score" in result:
                return result
            log.warning("Cohere relevancy: unexpected structure %s", result)
            return {}
        except Exception as exc:
            log.warning("Cohere relevancy call failed: %s", exc)
            return {}

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract(raw: dict, label: str) -> tuple[float, str, str]:
        """Parse (score, routing, reasoning) from an LLM response dict."""
        if not raw:
            log.warning("%s relevancy LLM returned empty — using fallback %.1f", label, FALLBACK_SCORE)
            return FALLBACK_SCORE, "manual_review", "LLM unavailable."

        score = float(raw.get("relevancy_score") or FALLBACK_SCORE)
        score = min(max(score, 0.0), 100.0)

        routing = raw.get("suggested_routing") or "manual_review"
        if routing not in ("auto_approve", "manual_review", "reject"):
            routing = "manual_review"

        reasoning = raw.get("reasoning") or ""
        return score, routing, reasoning

    @staticmethod
    def _resolve_routing(
        final_score: float,
        agreement:   bool,
        groq_routing: str,
        cohere_routing: str,
    ) -> str:
        """
        Determine final routing decision from scores and LLM suggestions.

        Priority:
        1. Score >= THRESHOLD_AUTO_APPROVE + both LLMs agree on auto_approve → auto_approve
        2. Both LLMs explicitly say reject AND score is low → reject
        3. Otherwise → manual_review (safe default — never auto-reject on score alone)

        NOTE: We intentionally do NOT hard-reject solely on score < threshold.
        The workflow's _insurance_route_selector makes the final call.
        This agent only sets routing_decision as a strong hint; the workflow
        router can still override to manual_review if data is missing.
        """
        if (
            final_score >= THRESHOLD_AUTO_APPROVE
            and agreement
            and groq_routing == "auto_approve"
            and cohere_routing == "auto_approve"
        ):
            return "auto_approve"

        # Only reject when BOTH LLMs independently say reject and score is genuinely low
        if (
            groq_routing == "reject"
            and cohere_routing == "reject"
            and final_score < THRESHOLD_MANUAL_REVIEW
        ):
            return "reject"

        # Default: manual review — let a human decide rather than auto-reject
        return "manual_review"

    @staticmethod
    def _get_system_prompt() -> str:
        from backend.prompts.insurance_prompts import RELEVANCY_VERIFICATION_SYSTEM
        return RELEVANCY_VERIFICATION_SYSTEM

    @staticmethod
    def _build_user_message(state: dict) -> str:
        """Assemble the relevancy verification user message from LangGraph state."""
        from backend.prompts.insurance_prompts import build_relevancy_user_message

        # Derive duration from parsed dates or default to 0
        parsed_claim = state.get("parsed_claim") or {}
        duration_days = 0
        try:
            from datetime import datetime
            adm = parsed_claim.get("admission_date") or ""
            dis = parsed_claim.get("discharge_date") or ""
            if adm and dis:
                fmt = "%d/%m/%Y"
                duration_days = max(0, (
                    datetime.strptime(dis, fmt) - datetime.strptime(adm, fmt)
                ).days)
        except Exception:
            pass

        return build_relevancy_user_message(
            claim_type         = state.get("claim_type") or parsed_claim.get("claim_type") or "General",
            diagnosis          = parsed_claim.get("primary_diagnosis") or "Not specified",
            hospital_name      = (state.get("hospital_name") or parsed_claim.get("hospital_name") or "Not specified"),
            duration_days      = duration_days,
            amount             = float(state.get("amount") or parsed_claim.get("total_amount_claimed") or 0),
            net_payable        = float(state.get("net_payable") or 0),
            is_emergency       = bool(parsed_claim.get("is_emergency", False)),
            coverage_confirmed = bool(state.get("coverage_confirmed", False)),
            exclusions         = state.get("exclusions_found") or [],
            validation_passed  = bool(state.get("validation_passed", True)),
            deductible         = float(state.get("deductible_applied") or 0),
            fraud_score        = float(state.get("fraud_score") or 0),
            fraud_risk         = state.get("fraud_risk") or "Low",
            fraud_flags        = state.get("fraud_flags") or [],
            policy_summary     = state.get("policy_context") or state.get("retrieval_summary") or "",
            claim_history      = state.get("history_summary") or state.get("past_claims_context") or "",
        )


async def relevancy_score_node(state: dict) -> dict:
    """LangGraph node entry point for the Relevancy Score Agent."""
    agent = RelevancyScoreAgent()
    return await agent.run(state)

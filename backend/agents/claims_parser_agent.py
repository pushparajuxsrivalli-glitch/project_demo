"""
MediGraph AI — Insurance Claims Parser Agent
=============================================
First structured node in the Insurance Workflow.

Responsibilities
----------------
- Parse insurance claim requests using LLM (Groq primary, regex fallback)
- Extract:
    * claim amount
    * hospitalization type
    * treatment type
    * patient name
    * admission/discharge dates
    * billing entities
    * hospital information

- Generate structured claim payloads
- Validate minimum claim completeness
- Generate downstream insurance validation context

Design
------
- Hybrid extraction:
    * LLM extraction (Groq) using CLAIMS_PARSER_SYSTEM prompt
    * regex fallback if LLM unavailable or fails
    * rule-based enrichment on top of LLM output
- No workflow-breaking failures — always returns partial state

FIXES applied
-------------
1. TypeError crash: parsed.get('total_amount_claimed', 0) can still return None
   when the LLM explicitly sets the field to null.  All format calls now guard
   with `float(...) or 0.0` so NoneType.__format__ never fires.
2. Same guard applied to the log.info amount field.
3. document_text passed to LLM is now capped at 3000 chars (was 2000 in prompt
   builder) so large OCR dumps don't cause token overflows.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("medigraph.claims_parser_agent")

AMOUNT_PATTERN = r"(?:₹|Rs\.?\s*|INR\s*)?([\d,]+(?:\.\d{1,2})?)"


@dataclass
class ClaimsParserResult:

    parsed_claim: dict[str, Any] = field(default_factory=dict)

    claim_complete: bool = False

    claim_summary: str = ""

    claims_parser_done: bool = False

    def to_state(self):
        return {
            "parsed_claim":        self.parsed_claim,
            "claim_complete":      self.claim_complete,
            "claim_summary":       self.claim_summary,
            "claims_parser_done":  self.claims_parser_done,
            # surface key fields at top-level state for downstream agents
            "parsed_claim_type":   self.parsed_claim.get("claim_type", "General"),
            # FIX: guard against LLM returning null for total_amount_claimed
            "parsed_amount":       float(self.parsed_claim.get("total_amount_claimed") or 0.0),
            "parsed_hospital":     self.parsed_claim.get("hospital_name") or "",
            "parsed_dates": {
                "admission_date":  self.parsed_claim.get("admission_date"),
                "discharge_date":  self.parsed_claim.get("discharge_date"),
            },
            "claim_entities":      self.parsed_claim,
            # FIX: surface intent_type at top level so validation/fraud agents
            # can short-circuit on state.get("intent_type") == "coverage_question"
            "intent_type":         self.parsed_claim.get("intent_type") or "",
        }


class ClaimsParserAgent:

    async def run(
        self,
        raw_text: str,
        document_text: str = "",
        claim_type_hint: str = "General",
        amount_hint: float = 0.0,
        hospital_hint: str = "",
        intent_hint: str = "",
    ) -> dict[str, Any]:
        """
        Parse a claim description.  Tries LLM first; falls back to regex.

        Parameters
        ----------
        raw_text        : claim_description from the user
        document_text   : OCR text from uploaded bill / discharge summary
        claim_type_hint : claim_type passed from the API (user-selected)
        amount_hint     : amount passed from the API
        hospital_hint   : hospital_name passed from the API
        intent_hint     : optional pre-classified intent ("claim_submission"|"coverage_question")
        """
        # ── 1. Try LLM parsing ────────────────────────────────────────────────
        parsed = await self._llm_parse(raw_text, document_text, intent_hint)

        # ── 2. If LLM failed or returned nothing useful, fall back to regex ───
        if not parsed:
            log.warning("LLM claims parsing failed — using regex fallback")
            parsed = self._regex_parse(raw_text)

        # ── 3. Merge API-level hints for fields the LLM left null ─────────────
        if not parsed.get("claim_type") or parsed.get("claim_type") == "General":
            if claim_type_hint and claim_type_hint != "General":
                parsed["claim_type"] = claim_type_hint

        if not parsed.get("total_amount_claimed") and amount_hint:
            parsed["total_amount_claimed"] = amount_hint

        if not parsed.get("hospital_name") and hospital_hint:
            parsed["hospital_name"] = hospital_hint

        # ── 4. Determine completeness ─────────────────────────────────────────
        has_amount = bool(
            parsed.get("total_amount_claimed")
            or parsed.get("claim_amounts")
        )
        has_type   = bool(parsed.get("claim_type"))
        complete   = has_amount and has_type

        # FIX: guard amount field — LLM may return null which breaks f-string :,.2f
        safe_amount = float(parsed.get("total_amount_claimed") or 0.0)

        summary = (
            f"Parsed {parsed.get('claim_type', 'General')} claim "
            f"for ₹{safe_amount:,.2f} "
            f"at {parsed.get('hospital_name') or 'unspecified hospital'}."
        )

        result = ClaimsParserResult(
            parsed_claim=parsed,
            claim_complete=complete,
            claim_summary=summary,
            claims_parser_done=True,
        )

        log.info(
            "Claims parsed | type=%s | amount=%.2f | complete=%s",
            parsed.get("claim_type", "General"),
            safe_amount,
            complete,
        )

        return result.to_state()

    # ── LLM parser ─────────────────────────────────────────────────────────────

    async def _llm_parse(
        self,
        claim_description: str,
        document_text: str,
        intent_hint: str = "",
    ) -> dict[str, Any]:
        """Call Groq with CLAIMS_PARSER_SYSTEM prompt; return parsed dict or {}."""
        try:
            from backend.utils.llm_clients import groq_json_completion
            from backend.prompts.insurance_prompts import (
                CLAIMS_PARSER_SYSTEM,
                build_claims_parser_user_message,
            )

            user_msg = build_claims_parser_user_message(
                claim_description=claim_description,
                document_text=document_text,
                intent_hint=intent_hint,
            )

            result = await groq_json_completion(
                system_prompt=CLAIMS_PARSER_SYSTEM,
                user_prompt=user_msg,
            )

            if isinstance(result, dict) and result:
                return result

            log.warning("LLM claims parser returned empty/invalid JSON: %s", result)
            return {}

        except Exception as exc:
            log.warning("LLM claims parser exception: %s", exc)
            return {}

    # ── Regex fallback parser ──────────────────────────────────────────────────

    def _regex_parse(self, raw_text: str) -> dict[str, Any]:
        """Best-effort regex extraction when LLM is unavailable."""
        lower = raw_text.lower()

        # Extract all monetary amounts
        raw_amounts = re.findall(AMOUNT_PATTERN, raw_text)
        amounts = []
        for a in raw_amounts:
            try:
                amounts.append(float(a.replace(",", "")))
            except ValueError:
                pass
        total_amount = max(amounts) if amounts else 0.0  # FIX: default 0.0 not None

        # Classify claim type
        claim_type = "General"
        if any(kw in lower for kw in ["hospital", "admission", "discharge", "ward", "icu", "inpatient"]):
            claim_type = "Hospitalization"
        elif any(kw in lower for kw in ["surgery", "operation", "surgical", "procedure"]):
            claim_type = "Surgery"
        elif any(kw in lower for kw in ["medicine", "pharmacy", "drug", "tablet", "capsule", "injection"]):
            claim_type = "Pharmacy"
        elif any(kw in lower for kw in ["lab", "test", "blood", "urine", "scan", "mri", "ct scan", "xray", "x-ray", "diagnostic"]):
            claim_type = "Lab Tests"
        elif any(kw in lower for kw in ["emergency", "ambulance", "casualty"]):
            claim_type = "Emergency"
        elif any(kw in lower for kw in ["consultation", "doctor visit", "opd", "outpatient"]):
            claim_type = "Consultation"

        # Check emergency flag
        is_emergency = any(kw in lower for kw in ["emergency", "urgent", "casualty", "ambulance"])

        return {
            "claim_type":            claim_type,
            "primary_diagnosis":     None,
            "hospital_name":         None,
            "treating_doctor":       None,
            "admission_date":        None,
            "discharge_date":        None,
            "total_amount_claimed":  total_amount,
            "claim_amounts":         amounts,
            "breakdown": {
                "room_rent":         None,
                "surgery_charges":   None,
                "doctor_fees":       None,
                "medicines":         None,
                "diagnostics":       None,
                "other":             None,
            },
            "is_emergency":          is_emergency,
            "is_cashless":           False,
            "policy_number":         None,
            "supporting_documents":  [],
            "parsed_confidence":     0.4,
            "parser_notes":          "Parsed via regex fallback — LLM unavailable.",
        }


async def claims_parser_node(state: dict) -> dict:
    """LangGraph node entry point for the Claims Parser Agent."""
    agent = ClaimsParserAgent()

    raw_text = (
        state.get("claim_description")
        or state.get("raw_text")
        or ""
    )
    # FIX: extracted_text is populated by document_pipeline_node which now
    # runs BEFORE claims_parser in the fixed graph topology. If background
    # OCR hasn't finished yet we fall back to the DB value (pipeline caches it).
    document_text = state.get("extracted_text") or ""

    # Pass intent_hint if the workflow pre-classified it (e.g. from _classify_intent).
    # This gives the LLM explicit framing: "coverage question" vs "claim submission".
    intent_hint = state.get("intent_type") or ""

    return await agent.run(
        raw_text=raw_text,
        document_text=document_text,
        claim_type_hint=state.get("claim_type") or "General",
        amount_hint=state.get("amount") or 0.0,
        hospital_hint=state.get("hospital_name") or "",
        intent_hint=intent_hint,
    )

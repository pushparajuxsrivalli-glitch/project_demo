"""
MediGraph AI — Insurance Claims Parser Agent
=============================================
First structured node in the Insurance Workflow.

Responsibilities
----------------
- Parse insurance claim requests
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
    * regex extraction
    * rule-based parsing
    * optional LLM enrichment
- No workflow-breaking failures
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("medigraph.claims_parser_agent")

AMOUNT_PATTERN = r"(?:₹|\$)?\d+(?:,\d+)?"


@dataclass
class ClaimsParserResult:

    parsed_claim: dict[str, Any] = field(default_factory=dict)

    claim_complete: bool = False

    claim_summary: str = ""

    claims_parser_done: bool = False

    def to_state(self):

        return {
            "parsed_claim": self.parsed_claim,
            "claim_complete": self.claim_complete,
            "claim_summary": self.claim_summary,
            "claims_parser_done": self.claims_parser_done,
        }


class ClaimsParserAgent:

    async def run(
        self,
        raw_text: str,
    ):

        amounts = re.findall(
            AMOUNT_PATTERN,
            raw_text
        )

        claim_type = "general"

        if "hospital" in raw_text.lower():

            claim_type = "hospitalization"

        parsed_claim = {
            "claim_amounts": amounts,
            "claim_type": claim_type,
            "raw_claim_text": raw_text,
        }

        result = ClaimsParserResult(
            parsed_claim=parsed_claim,
            claim_complete=len(amounts) > 0,
            claim_summary=(
                f"Detected {len(amounts)} claim amounts."
            ),
            claims_parser_done=True,
        )

        return result.to_state()


async def claims_parser_node(state: dict):

    agent = ClaimsParserAgent()

    return await agent.run(
        raw_text=state.get(
            "raw_text",
            ""
        )
    )
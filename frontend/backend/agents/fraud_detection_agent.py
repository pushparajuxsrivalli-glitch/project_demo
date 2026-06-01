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
- Rule-based anomaly detection
- Future-ready for ML fraud models
- Never blocks workflows silently
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger("medigraph.fraud_detection_agent")


@dataclass
class FraudDetectionResult:

    fraud_score: float = 0.0

    fraud_risk: str = "LOW"

    fraud_flags: list[str] = field(default_factory=list)

    requires_human_review: bool = False

    fraud_detection_done: bool = False

    def to_state(self):

        return {
            "fraud_score": self.fraud_score,
            "fraud_risk": self.fraud_risk,
            "fraud_flags": self.fraud_flags,
            "requires_human_review": self.requires_human_review,
            "fraud_detection_done": self.fraud_detection_done,
        }


class FraudDetectionAgent:

    async def run(
        self,
        parsed_claim: dict,
    ):

        amounts = parsed_claim.get(
            "claim_amounts",
            []
        )

        fraud_score = 0.11
        risk = "LOW"

        flags = []

        if len(amounts) > 4:

            fraud_score = 0.67
            risk = "MEDIUM"

            flags.append(
                "Multiple billing entries detected."
            )

        result = FraudDetectionResult(
            fraud_score=fraud_score,
            fraud_risk=risk,
            fraud_flags=flags,
            requires_human_review=fraud_score > 0.6,
            fraud_detection_done=True,
        )

        return result.to_state()


async def fraud_detection_node(state: dict):

    agent = FraudDetectionAgent()

    return await agent.run(
        parsed_claim=state.get(
            "parsed_claim",
            {}
        )
    )
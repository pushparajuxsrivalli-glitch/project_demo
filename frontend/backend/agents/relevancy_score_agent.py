"""
MediGraph AI — Relevancy Score Agent
=====================================
Runs after Fraud Detection Agent.

Responsibilities
----------------
- Compare:
    * Groq insurance reasoning
    * Cohere insurance reasoning

- Generate:
    * agreement score
    * confidence delta
    * human-review recommendation

- Determine if the claim:
    * can proceed automatically
    * requires human validation

Design
------
- Pure scoring node
- No generation
- Supports multi-LLM consensus routing
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("medigraph.relevancy_score_agent")


@dataclass
class RelevancyScoreResult:

    groq_score: float

    cohere_score: float

    agreement_delta: float

    average_score: float

    requires_human_review: bool

    scoring_done: bool = True

    def to_state(self):

        return {
            "groq_score": self.groq_score,
            "cohere_score": self.cohere_score,
            "agreement_delta": self.agreement_delta,
            "average_score": self.average_score,
            "requires_human_review": self.requires_human_review,
            "scoring_done": self.scoring_done,
        }


class RelevancyScoreAgent:

    async def run(
        self,
        groq_score: float,
        cohere_score: float,
    ):

        delta = abs(
            groq_score - cohere_score
        )

        average = (
            groq_score + cohere_score
        ) / 2

        requires_review = delta > 0.10

        result = RelevancyScoreResult(
            groq_score=groq_score,
            cohere_score=cohere_score,
            agreement_delta=delta,
            average_score=average,
            requires_human_review=requires_review,
        )

        return result.to_state()


async def relevancy_score_node(state: dict):

    agent = RelevancyScoreAgent()

    return await agent.run(
        groq_score=state.get(
            "groq_score",
            0.0
        ),
        cohere_score=state.get(
            "cohere_score",
            0.0
        ),
    )
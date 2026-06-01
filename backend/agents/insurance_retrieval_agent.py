"""
MediGraph AI — Insurance Retrieval Agent
=========================================
Insurance RAG retrieval node.

Responsibilities
----------------
- Retrieve policy clauses from ChromaDB
- Retrieve:
    * exclusions
    * reimbursements
    * waiting periods
    * coverage clauses
    * fraud policies

- Build grounded insurance context
- Return retrieval metadata
- Support hybrid retrieval

Design
------
- Pure RAG retrieval node
- No reasoning
- Uses InsuranceRAG abstraction
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from backend.rag.insurance_rag import insurance_rag as _insurance_rag

log = logging.getLogger("medigraph.insurance_retrieval_agent")


@dataclass
class InsuranceRetrievalResult:

    retrieved_chunks: list[dict] = field(default_factory=list)

    retrieval_summary: str = ""

    retrieval_done: bool = False

    def to_state(self):

        return {
            "retrieved_chunks": self.retrieved_chunks,
            "retrieval_summary": self.retrieval_summary,
            "retrieval_done": self.retrieval_done,
        }


class InsuranceRetrievalAgent:

    async def run(
        self,
        query: str,
        claim_type: str = "General",
    ):
        rag_result = await _insurance_rag.retrieve_for_claim_validation(
            claim_type=claim_type,
            claim_description=query,
        )
        chunks = [c.to_dict() for c in rag_result.chunks]

        result = InsuranceRetrievalResult(
            retrieved_chunks=chunks,
            retrieval_summary=(
                f"Retrieved {len(chunks)} policy chunks."
            ),
            retrieval_done=True,
        )

        return result.to_state()


async def insurance_policy_retrieval_node(state: dict):

    agent = InsuranceRetrievalAgent()

    # FIX #2: read claim_description (the key set by run_insurance_workflow),
    # falling back to raw_text for any legacy callers.
    query = (
        state.get("claim_description")
        or state.get("raw_text")
        or ""
    )

    claim_type = state.get("claim_type") or state.get("parsed_claim_type") or "General"
    return await agent.run(query=query, claim_type=claim_type)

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

from backend.rag.insurance_rag import InsuranceRAG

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

    def __init__(self):

        self.rag = InsuranceRAG()

    async def run(
        self,
        query: str,
    ):

        chunks = await self.rag.retrieve(query)

        result = InsuranceRetrievalResult(
            retrieved_chunks=chunks,
            retrieval_summary=(
                f"Retrieved {len(chunks)} policy chunks."
            ),
            retrieval_done=True,
        )

        return result.to_state()


async def insurance_retrieval_node(state: dict):

    agent = InsuranceRetrievalAgent()

    return await agent.run(
        query=state.get(
            "raw_text",
            ""
        )
    )
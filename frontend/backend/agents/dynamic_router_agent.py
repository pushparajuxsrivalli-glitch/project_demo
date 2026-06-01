"""
MediGraph AI — Dynamic Router Agent
====================================
Final node in the Shared Document Intelligence Pipeline.

Responsibilities
----------------
- Route validated document outputs into the correct downstream workflow
- Dynamically decide the next LangGraph branch based on:
    * workflow_type
    * document_type
    * extracted entities
    * validation status
    * emergency flags
    * insurance relevance

Routing Targets
----------------
Medical Workflow:
    - prescription_flow
    - diagnosis_flow
    - emergency_flow
    - general_medical_flow

Insurance Workflow:
    - insurance_claim_flow
    - fraud_review_flow
    - human_review_flow

Design
------
- Pure routing node
- No LLM calls
- Stateless logic
- Deterministic conditional branching
- LangGraph conditional-edge compatible
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("medigraph.dynamic_router_agent")


@dataclass
class DynamicRoutingDecision:

    next_route: str

    routing_reason: str

    routing_complete: bool = True

    def to_state(self):

        return {
            "next_route": self.next_route,
            "routing_reason": self.routing_reason,
            "routing_complete": self.routing_complete,
        }


class DynamicRouterAgent:

    async def run(
        self,
        workflow_type: str,
        doc_type: str,
        emergency_detected: bool = False,
    ):

        if emergency_detected:

            result = DynamicRoutingDecision(
                next_route="emergency_flow",
                routing_reason="Emergency symptoms detected."
            )

            return result.to_state()

        if workflow_type == "medical":

            if doc_type == "prescription":

                result = DynamicRoutingDecision(
                    next_route="prescription_flow",
                    routing_reason="Prescription document identified."
                )

                return result.to_state()

            if doc_type in [
                "lab_report",
                "scan_report",
                "medical_report"
            ]:

                result = DynamicRoutingDecision(
                    next_route="diagnosis_flow",
                    routing_reason="Medical report routed for diagnosis."
                )

                return result.to_state()

            result = DynamicRoutingDecision(
                next_route="general_medical_flow",
                routing_reason="General medical routing selected."
            )

            return result.to_state()

        if workflow_type == "insurance":

            if doc_type in [
                "bill",
                "insurance_claim",
                "discharge_summary"
            ]:

                result = DynamicRoutingDecision(
                    next_route="insurance_claim_flow",
                    routing_reason="Insurance workflow selected."
                )

                return result.to_state()

            result = DynamicRoutingDecision(
                next_route="human_review_flow",
                routing_reason="Unknown insurance document."
            )

            return result.to_state()

        result = DynamicRoutingDecision(
            next_route="unknown_flow",
            routing_reason="Unable to determine workflow."
        )

        return result.to_state()


async def dynamic_router_node(state: dict):

    agent = DynamicRouterAgent()

    return await agent.run(
        workflow_type=state.get(
            "workflow_type",
            "medical"
        ),
        doc_type=state.get(
            "doc_type",
            "unknown"
        ),
        emergency_detected=state.get(
            "emergency_detected",
            False
        ),
    )
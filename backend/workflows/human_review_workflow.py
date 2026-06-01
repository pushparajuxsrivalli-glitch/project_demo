"""
MediGraph AI — Human Review Workflow
=====================================
Enterprise human-in-the-loop orchestration layer for:
- doctor verification
- insurance approval review
- fraud escalation review
- emergency override review
- guardrail escalation review

IMPORTANT
---------
This is NOT a standalone LangGraph graph.

This module acts as:
    workflow pause/resume coordinator

It integrates with:
- medical_workflow.py
- insurance_workflow.py
- trace_workflow.py
- workflow_tracker.py
- status_updater.py

Responsibilities
----------------
1. Create human review packages
2. Persist review requests
3. Pause workflows
4. Broadcast realtime review events
5. Resume workflows after approval/rejection
6. Maintain audit trail
7. Support doctor + insurance reviewer flows

Architecture
------------
Medical Workflow
    ↓
human_verification_node
    ↓
HumanReviewWorkflow.pause_for_review()
    ↓
Doctor UI / Reviewer UI
    ↓
approve_review() / reject_review()
    ↓
resume_workflow()

Insurance Workflow
    ↓
human_verification_node
    ↓
HumanReviewWorkflow.pause_for_review()
    ↓
Insurance reviewer UI
    ↓
resume_workflow()

Usage
-----
    workflow = HumanReviewWorkflow()

    await workflow.pause_for_review(
        trace_id=trace_id,
        workflow_type="medical",
        review_type="doctor_review",
        review_reason="Confidence disagreement",
        state=state,
    )

    await workflow.approve_review(
        review_id=12,
        reviewer_notes="Approved by doctor",
    )
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any
from uuid import uuid4

from backend.tracing.status_updater import (
    status_updater,
)

from backend.tracing.workflow_tracker import (
    WorkflowTracker,
)

log = logging.getLogger(
    "medigraph.human_review_workflow"
)


# ══════════════════════════════════════════════════════════════════════════════
#  REVIEW TYPES
# ══════════════════════════════════════════════════════════════════════════════

REVIEW_DOCTOR = "doctor_review"

REVIEW_INSURANCE = "insurance_review"

REVIEW_FRAUD = "fraud_review"

REVIEW_EMERGENCY = "emergency_review"

REVIEW_GUARDRAIL = "guardrail_review"


# ══════════════════════════════════════════════════════════════════════════════
#  HUMAN REVIEW WORKFLOW
# ══════════════════════════════════════════════════════════════════════════════

class HumanReviewWorkflow:

    """
    Enterprise human review coordinator.
    """

    def __init__(self):

        self.active_reviews: dict[str, dict] = {}

    # ════════════════════════════════════════════════════════════════════════
    #  CREATE REVIEW PACKAGE
    # ════════════════════════════════════════════════════════════════════════

    async def create_review_package(
        self,
        workflow_type: str,
        review_type: str,
        review_reason: str,
        state: dict,
    ) -> dict[str, Any]:

        """
        Build reviewer-facing package.
        """

        review_id = str(uuid4())

        package = {
            "review_id": review_id,
            "workflow_type": workflow_type,
            "review_type": review_type,
            "review_reason": review_reason,
            "created_at": datetime.utcnow().isoformat(),
            "status": "pending",
            "patient_id": state.get(
                "patient_id"
            ),
            "session_id": state.get(
                "session_id"
            ),
            "trace_id": state.get(
                "trace_id"
            ),
            "summary": self._build_summary(
                workflow_type,
                state,
            ),
            "review_payload": self._extract_payload(
                workflow_type,
                state,
            ),
            "priority": self._determine_priority(
                review_type,
                state,
            ),
        }

        self.active_reviews[
            review_id
        ] = package

        log.info(
            "Human review package created | %s",
            review_id
        )

        return package

    # ════════════════════════════════════════════════════════════════════════
    #  PAUSE WORKFLOW
    # ════════════════════════════════════════════════════════════════════════

    async def pause_for_review(
        self,
        workflow_type: str,
        review_type: str,
        review_reason: str,
        state: dict,
    ) -> dict:

        """
        Pause workflow and create review package.
        """

        review_package = await self.create_review_package(
            workflow_type=workflow_type,
            review_type=review_type,
            review_reason=review_reason,
            state=state,
        )

        trace_id = state.get(
            "trace_id",
            ""
        )

        session_id = state.get(
            "session_id",
            ""
        )

        workflow_name = (
            f"{workflow_type}_workflow"
        )

        # ── realtime status update ────────────────────────────────────────

        await status_updater.human_review_required(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            reason=review_reason,
        )

        # ── persist review request ────────────────────────────────────────

        await self._persist_review(
            review_package
        )

        log.warning(
            "Workflow paused for review | %s",
            review_package["review_id"]
        )

        return {
            "human_review_pending": True,
            "review_id": review_package[
                "review_id"
            ],
            "review_package": review_package,
            "routing_decision": "human_review",
            "workflow_paused": True,
        }

    # ════════════════════════════════════════════════════════════════════════
    #  APPROVE REVIEW
    # ════════════════════════════════════════════════════════════════════════

    async def approve_review(
        self,
        review_id: str,
        reviewer_notes: str = "",
    ) -> dict:

        """
        Approve paused workflow.
        """

        review = self.active_reviews.get(
            review_id
        )

        if not review:

            raise ValueError(
                f"Review not found: {review_id}"
            )

        review["status"] = "approved"

        review["reviewed_at"] = (
            datetime.utcnow().isoformat()
        )

        review["reviewer_notes"] = (
            reviewer_notes
        )

        await self._persist_review(
            review
        )

        log.info(
            "Review approved | %s",
            review_id
        )

        return {
            "review_id": review_id,
            "approved": True,
            "reviewer_notes": reviewer_notes,
        }

    # ════════════════════════════════════════════════════════════════════════
    #  REJECT REVIEW
    # ════════════════════════════════════════════════════════════════════════

    async def reject_review(
        self,
        review_id: str,
        reviewer_notes: str = "",
    ) -> dict:

        """
        Reject paused workflow.
        """

        review = self.active_reviews.get(
            review_id
        )

        if not review:

            raise ValueError(
                f"Review not found: {review_id}"
            )

        review["status"] = "rejected"

        review["reviewed_at"] = (
            datetime.utcnow().isoformat()
        )

        review["reviewer_notes"] = (
            reviewer_notes
        )

        await self._persist_review(
            review
        )

        log.warning(
            "Review rejected | %s",
            review_id
        )

        return {
            "review_id": review_id,
            "approved": False,
            "reviewer_notes": reviewer_notes,
        }

    # ════════════════════════════════════════════════════════════════════════
    #  RESUME WORKFLOW
    # ════════════════════════════════════════════════════════════════════════

    async def resume_workflow(
        self,
        review_id: str,
        updated_state: dict | None = None,
    ) -> dict:

        """
        Resume paused workflow after human approval.
        """

        review = self.active_reviews.get(
            review_id
        )

        if not review:

            raise ValueError(
                f"Review not found: {review_id}"
            )

        updated_state = updated_state or {}

        trace_id = review.get(
            "trace_id",
            ""
        )

        workflow_type = review.get(
            "workflow_type",
            ""
        )

        session_id = review.get(
            "session_id",
            ""
        )

        workflow_name = (
            f"{workflow_type}_workflow"
        )

        await status_updater.workflow_started(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
        )

        log.info(
            "Workflow resumed | review=%s",
            review_id
        )

        return {
            "workflow_resumed": True,
            "review_id": review_id,
            "updated_state": updated_state,
        }

    # ════════════════════════════════════════════════════════════════════════
    #  REVIEW LOOKUP
    # ════════════════════════════════════════════════════════════════════════

    async def get_review(
        self,
        review_id: str,
    ) -> dict | None:

        return self.active_reviews.get(
            review_id
        )

    async def get_pending_reviews(
        self,
    ) -> list[dict]:

        return [
            r
            for r in self.active_reviews.values()
            if r["status"] == "pending"
        ]

    # ════════════════════════════════════════════════════════════════════════
    #  INTERNAL HELPERS
    # ════════════════════════════════════════════════════════════════════════

    def _build_summary(
        self,
        workflow_type: str,
        state: dict,
    ) -> str:

        if workflow_type == "medical":

            diagnosis = state.get(
                "provisional_diagnosis",
                "Unknown"
            )

            confidence = state.get(
                "final_confidence",
                0
            )

            return (
                f"Medical review required for "
                f"diagnosis '{diagnosis}' "
                f"with confidence {confidence}%."
            )

        if workflow_type == "insurance":

            claim_type = state.get(
                "claim_type",
                "Unknown"
            )

            fraud_risk = state.get(
                "fraud_risk",
                "Low"
            )

            return (
                f"Insurance review required for "
                f"claim '{claim_type}' "
                f"with fraud risk '{fraud_risk}'."
            )

        return "Human review required."

    def _extract_payload(
        self,
        workflow_type: str,
        state: dict,
    ) -> dict:

        if workflow_type == "medical":

            return {
                "symptoms": state.get(
                    "symptoms",
                    []
                ),
                "diagnosis": state.get(
                    "provisional_diagnosis"
                ),
                "confidence": state.get(
                    "final_confidence"
                ),
                "recommended_tests": state.get(
                    "recommended_tests",
                    []
                ),
                "next_steps": state.get(
                    "next_steps",
                    []
                ),
            }

        if workflow_type == "insurance":

            return {
                "claim_amount": state.get(
                    "amount"
                ),
                "claim_type": state.get(
                    "claim_type"
                ),
                "fraud_score": state.get(
                    "fraud_score"
                ),
                "validation_notes": state.get(
                    "validation_notes",
                    []
                ),
            }

        return {}

    def _determine_priority(
        self,
        review_type: str,
        state: dict,
    ) -> str:

        if review_type == REVIEW_EMERGENCY:
            return "critical"

        if review_type == REVIEW_FRAUD:
            return "high"

        confidence = state.get(
            "final_confidence",
            100
        )

        if confidence < 50:
            return "high"

        return "medium"

    async def _persist_review(
        self,
        review_package: dict,
    ):

        """
        Persist review to DB.
        """

        try:

            from backend.database.db_manager import db

            await db.save_human_review(
                review_package
            )

        except Exception as exc:

            log.warning(
                "Review persistence failed: %s",
                exc
            )


# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL INSTANCE
# ══════════════════════════════════════════════════════════════════════════════

human_review_workflow = HumanReviewWorkflow()
"""
MediGraph AI — Workflow Tracker
================================
High-level LangGraph workflow instrumentation wrapper.

Purpose
-------
This file acts as the orchestration layer BETWEEN:
    LangGraph workflows
        ↓
    trace_manager.py

Responsibilities
----------------
- Automatically track workflow node execution
- Auto-start trace steps
- Auto-complete trace steps
- Auto-fail trace steps
- Measure execution latency
- Attach workflow metadata
- Reduce repeated tracing boilerplate
- Standardize workflow observability

IMPORTANT
---------
This file DOES NOT manage traces directly.
It WRAPS the lower-level TraceManager.

Used by:
---------
- medical_workflow.py
- insurance_workflow.py
- shared_document_pipeline.py
- human_review_workflow.py
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import uuid4

from backend.tracing.trace_manager import TraceManager

log = logging.getLogger("medigraph.workflow_tracker")


class WorkflowTracker:

    """
    Enterprise workflow execution tracker.
    """

    def __init__(
        self,
        workflow_name: str,
        trace_id: str | None = None,
    ):

        self.workflow_name = workflow_name

        self.trace_id = (
            trace_id
            if trace_id
            else str(uuid4())
        )

        self.trace_manager = TraceManager()

        self.started = False

    # ════════════════════════════════════════════════════════════════════════
    #  TRACE LIFECYCLE
    # ════════════════════════════════════════════════════════════════════════

    async def start_workflow(
        self,
        session_id: str,
        patient_id: str | None = None,
        metadata: dict | None = None,
    ):

        metadata = metadata or {}

        await self.trace_manager.start_trace(
            trace_id=self.trace_id,
            workflow_name=self.workflow_name,
            session_id=session_id,
            patient_id=patient_id,
            metadata=metadata,
        )

        self.started = True

        log.info(
            "Workflow trace started | %s",
            self.trace_id
        )

        return self.trace_id

    async def complete_workflow(
        self,
        final_state: dict | None = None,
    ):

        final_state = final_state or {}

        await self.trace_manager.complete_trace(
            trace_id=self.trace_id,
            final_state=final_state,
        )

        log.info(
            "Workflow completed | %s",
            self.trace_id
        )

    async def fail_workflow(
        self,
        error: str,
    ):

        await self.trace_manager.fail_trace(
            trace_id=self.trace_id,
            error=error,
        )

        log.error(
            "Workflow failed | %s | %s",
            self.trace_id,
            error
        )

    # ════════════════════════════════════════════════════════════════════════
    #  NODE TRACKING
    # ════════════════════════════════════════════════════════════════════════

    async def track_node(
        self,
        node_name: str,
        node_callable,
        state: dict,
    ) -> dict:

        """
        Execute and instrument a workflow node.
        """

        step_id = str(uuid4())

        started_at = time.time()

        await self.trace_manager.start_step(
            trace_id=self.trace_id,
            step_id=step_id,
            step_name=node_name,
            metadata={
                "workflow": self.workflow_name
            },
        )

        try:

            result = await node_callable(state)

            latency = round(
                time.time() - started_at,
                3
            )

            await self.trace_manager.complete_step(
                trace_id=self.trace_id,
                step_id=step_id,
                output=result,
                latency=latency,
            )

            log.info(
                "Node completed | %s | %.3fs",
                node_name,
                latency
            )

            return result

        except Exception as exc:

            latency = round(
                time.time() - started_at,
                3
            )

            await self.trace_manager.fail_step(
                trace_id=self.trace_id,
                step_id=step_id,
                error=str(exc),
                latency=latency,
            )

            log.exception(
                "Node failed | %s",
                node_name
            )

            raise exc

    # ════════════════════════════════════════════════════════════════════════
    #  CUSTOM EVENTS
    # ════════════════════════════════════════════════════════════════════════

    async def add_event(
        self,
        event_name: str,
        payload: dict,
    ):

        await self.trace_manager.add_event(
            trace_id=self.trace_id,
            event_name=event_name,
            payload=payload,
        )

    # ════════════════════════════════════════════════════════════════════════
    #  ACCESSORS
    # ════════════════════════════════════════════════════════════════════════

    def get_trace_id(self):

        return self.trace_id
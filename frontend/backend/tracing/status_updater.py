"""
MediGraph AI — Realtime Status Updater
=======================================
Realtime workflow state synchronization layer.

Purpose
-------
Acts as the bridge BETWEEN:
    backend workflows
        ↓
    websocket streaming
        ↓
    frontend trace dashboards

Responsibilities
----------------
- Push realtime workflow updates
- Push agent execution states
- Push LangGraph node statuses
- Push human-review events
- Push insurance validation events
- Push emergency escalation events
- Broadcast websocket payloads
- Stream frontend trace updates

IMPORTANT
---------
This file DOES NOT manage traces.
It only BROADCASTS workflow state updates.

Used by:
---------
- workflow_tracker.py
- websocket_routes.py
- frontend trace dashboard
- live workflow monitor
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any

log = logging.getLogger("medigraph.status_updater")


# ══════════════════════════════════════════════════════════════════════════════
#  STATUS EVENT MODEL
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class WorkflowStatusEvent:

    trace_id: str

    workflow_name: str

    event_type: str

    node_name: str

    status: str

    timestamp: str

    metadata: dict[str, Any]

    message: str

    def to_dict(self):

        return asdict(self)


# ══════════════════════════════════════════════════════════════════════════════
#  STATUS UPDATER
# ══════════════════════════════════════════════════════════════════════════════

class StatusUpdater:

    """
    Enterprise realtime workflow broadcaster.
    """

    def __init__(self):

        self.connections: dict[str, Any] = {}

        self.active_workflows: dict[str, Any] = {}

    # ════════════════════════════════════════════════════════════════════════
    #  CONNECTION MANAGEMENT
    # ════════════════════════════════════════════════════════════════════════

    async def register_connection(
        self,
        session_id: str,
        websocket,
    ):

        self.connections[session_id] = websocket

        log.info(
            "Websocket connected | %s",
            session_id
        )

    async def unregister_connection(
        self,
        session_id: str,
    ):

        if session_id in self.connections:

            del self.connections[session_id]

            log.info(
                "Websocket disconnected | %s",
                session_id
            )

    # ════════════════════════════════════════════════════════════════════════
    #  EVENT EMISSION
    # ════════════════════════════════════════════════════════════════════════

    async def emit_status(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
        node_name: str,
        status: str,
        message: str,
        event_type: str = "workflow_update",
        metadata: dict | None = None,
    ):

        metadata = metadata or {}

        event = WorkflowStatusEvent(
            trace_id=trace_id,
            workflow_name=workflow_name,
            event_type=event_type,
            node_name=node_name,
            status=status,
            timestamp=datetime.utcnow().isoformat(),
            metadata=metadata,
            message=message,
        )

        payload = event.to_dict()

        websocket = self.connections.get(
            session_id
        )

        if websocket:

            try:

                await websocket.send_json(
                    payload
                )

            except Exception as exc:

                log.warning(
                    "Websocket send failed: %s",
                    exc
                )

        log.info(
            "Status emitted | %s | %s",
            node_name,
            status
        )

        return payload

    # ════════════════════════════════════════════════════════════════════════
    #  COMMON EVENTS
    # ════════════════════════════════════════════════════════════════════════

    async def workflow_started(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
    ):

        return await self.emit_status(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            node_name="workflow",
            status="started",
            message="Workflow execution started.",
        )

    async def workflow_completed(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
    ):

        return await self.emit_status(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            node_name="workflow",
            status="completed",
            message="Workflow execution completed.",
        )

    async def workflow_failed(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
        error: str,
    ):

        return await self.emit_status(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            node_name="workflow",
            status="failed",
            message=error,
            event_type="workflow_error",
        )

    async def node_started(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
        node_name: str,
    ):

        return await self.emit_status(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            node_name=node_name,
            status="running",
            message=f"{node_name} execution started.",
        )

    async def node_completed(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
        node_name: str,
    ):

        return await self.emit_status(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            node_name=node_name,
            status="completed",
            message=f"{node_name} completed successfully.",
        )

    async def human_review_required(
        self,
        session_id: str,
        trace_id: str,
        workflow_name: str,
        reason: str,
    ):

        return await self.emit_status(
            session_id=session_id,
            trace_id=trace_id,
            workflow_name=workflow_name,
            node_name="human_review",
            status="waiting",
            message=reason,
            event_type="human_review_required",
        )


# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL INSTANCE
# ══════════════════════════════════════════════════════════════════════════════

status_updater = StatusUpdater()
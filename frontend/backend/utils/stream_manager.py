"""
MediGraph AI — Enterprise Stream Manager
=========================================
Centralized realtime streaming infrastructure layer.

Responsibilities
----------------
- Token streaming
- Workflow event streaming
- Agent execution streaming
- Trace event broadcasting
- Websocket broadcasting
- Session-based subscriptions
- Trace subscriptions
- Human-review streaming
- Insurance workflow streaming
- Frontend realtime synchronization
- Stream buffering
- Event replay support

Architecture
-------------
workflow_tracker.py
        ↓
status_updater.py
        ↓
stream_manager.py
        ↓
websocket_routes.py
        ↓
frontend

Used by
-------
- websocket_routes.py
- status_updater.py
- workflow_tracker.py
- trace_manager.py
- all LangGraph workflows
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, AsyncGenerator
from uuid import uuid4

log = logging.getLogger(
    "medigraph.stream_manager"
)

# ══════════════════════════════════════════════════════════════════════════════
#  EVENT MODEL
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class StreamEvent:

    event_id: str

    event_type: str

    session_id: str | None

    trace_id: str | None

    source_agent: str

    content: Any

    timestamp: str

    metadata: dict[str, Any]

    workflow_type: str | None = None

    severity: str = "info"

    def to_dict(self):

        return asdict(self)


# ══════════════════════════════════════════════════════════════════════════════
#  STREAM MANAGER
# ══════════════════════════════════════════════════════════════════════════════


class StreamManager:

    """
    Enterprise realtime streaming manager.
    """

    def __init__(self):

        # ── websocket subscriptions ───────────────────────────────────────

        self.session_subscribers = defaultdict(set)

        self.trace_subscribers = defaultdict(set)

        self.review_subscribers = set()

        # ── event buffering ───────────────────────────────────────────────

        self.session_buffers = defaultdict(
            lambda: deque(maxlen=200)
        )

        self.trace_buffers = defaultdict(
            lambda: deque(maxlen=500)
        )

        # ── active stream registry ────────────────────────────────────────

        self.active_streams = {}

    # ════════════════════════════════════════════════════════════════════════
    #  SUBSCRIPTION MANAGEMENT
    # ════════════════════════════════════════════════════════════════════════

    async def subscribe_session(
        self,
        session_id: str,
        websocket,
    ):

        self.session_subscribers[
            session_id
        ].add(websocket)

        log.info(
            "Session subscriber added | %s",
            session_id
        )

    async def unsubscribe_session(
        self,
        session_id: str,
        websocket,
    ):

        if (
            session_id
            in self.session_subscribers
        ):

            self.session_subscribers[
                session_id
            ].discard(websocket)

        log.info(
            "Session subscriber removed | %s",
            session_id
        )

    async def subscribe_trace(
        self,
        trace_id: str,
        websocket,
    ):

        self.trace_subscribers[
            trace_id
        ].add(websocket)

        log.info(
            "Trace subscriber added | %s",
            trace_id
        )

    async def unsubscribe_trace(
        self,
        trace_id: str,
        websocket,
    ):

        if trace_id in self.trace_subscribers:

            self.trace_subscribers[
                trace_id
            ].discard(websocket)

        log.info(
            "Trace subscriber removed | %s",
            trace_id
        )

    async def subscribe_reviews(
        self,
        websocket,
    ):

        self.review_subscribers.add(
            websocket
        )

        log.info(
            "Review subscriber added"
        )

    async def unsubscribe_reviews(
        self,
        websocket,
    ):

        self.review_subscribers.discard(
            websocket
        )

        log.info(
            "Review subscriber removed"
        )

    # ════════════════════════════════════════════════════════════════════════
    #  EVENT CREATION
    # ════════════════════════════════════════════════════════════════════════

    async def create_event(
        self,
        event_type: str,
        source_agent: str,
        content: Any,
        session_id: str | None = None,
        trace_id: str | None = None,
        metadata: dict | None = None,
        workflow_type: str | None = None,
        severity: str = "info",
    ) -> StreamEvent:

        metadata = metadata or {}

        event = StreamEvent(
            event_id=str(uuid4()),
            event_type=event_type,
            session_id=session_id,
            trace_id=trace_id,
            source_agent=source_agent,
            content=content,
            timestamp=datetime.utcnow().isoformat(),
            metadata=metadata,
            workflow_type=workflow_type,
            severity=severity,
        )

        return event

    # ════════════════════════════════════════════════════════════════════════
    #  EVENT EMISSION
    # ════════════════════════════════════════════════════════════════════════

    async def emit_event(
        self,
        event_type: str,
        source_agent: str,
        content: Any,
        session_id: str | None = None,
        trace_id: str | None = None,
        metadata: dict | None = None,
        workflow_type: str | None = None,
        severity: str = "info",
    ) -> dict:

        event = await self.create_event(
            event_type=event_type,
            source_agent=source_agent,
            content=content,
            session_id=session_id,
            trace_id=trace_id,
            metadata=metadata,
            workflow_type=workflow_type,
            severity=severity,
        )

        payload = event.to_dict()

        # ── buffer event ──────────────────────────────────────────────────

        if session_id:

            self.session_buffers[
                session_id
            ].append(payload)

        if trace_id:

            self.trace_buffers[
                trace_id
            ].append(payload)

        # ── broadcast ─────────────────────────────────────────────────────

        await self._broadcast_event(
            payload,
            session_id=session_id,
            trace_id=trace_id,
            event_type=event_type,
        )

        log.info(
            "Event streamed | %s | %s",
            source_agent,
            event_type
        )

        return payload

    # ════════════════════════════════════════════════════════════════════════
    #  TOKEN STREAMING
    # ════════════════════════════════════════════════════════════════════════

    async def stream_tokens(
        self,
        text: str,
        delay: float = 0.015,
    ) -> AsyncGenerator[str, None]:

        """
        Async token generator for live LLM streaming.
        """

        tokens = text.split()

        for token in tokens:

            yield token + " "

            await asyncio.sleep(delay)

    async def stream_llm_response(
        self,
        session_id: str,
        trace_id: str,
        source_agent: str,
        text: str,
        delay: float = 0.015,
    ):

        """
        Stream tokenized LLM response to frontend.
        """

        async for token in self.stream_tokens(
            text,
            delay=delay,
        ):

            await self.emit_event(
                event_type="token_stream",
                source_agent=source_agent,
                content=token,
                session_id=session_id,
                trace_id=trace_id,
            )

    # ════════════════════════════════════════════════════════════════════════
    #  BROADCASTING
    # ════════════════════════════════════════════════════════════════════════

    async def _broadcast_event(
        self,
        payload: dict,
        session_id: str | None = None,
        trace_id: str | None = None,
        event_type: str | None = None,
    ):

        dead_connections = []

        # ── session subscribers ───────────────────────────────────────────

        if session_id:

            for ws in self.session_subscribers[
                session_id
            ]:

                try:

                    await ws.send_json(payload)

                except Exception:

                    dead_connections.append(
                        ("session", session_id, ws)
                    )

        # ── trace subscribers ─────────────────────────────────────────────

        if trace_id:

            for ws in self.trace_subscribers[
                trace_id
            ]:

                try:

                    await ws.send_json(payload)

                except Exception:

                    dead_connections.append(
                        ("trace", trace_id, ws)
                    )

        # ── review subscribers ────────────────────────────────────────────

        if event_type in [
            "human_review_required",
            "review_completed",
        ]:

            for ws in self.review_subscribers:

                try:

                    await ws.send_json(payload)

                except Exception:

                    dead_connections.append(
                        ("review", None, ws)
                    )

        # ── cleanup ───────────────────────────────────────────────────────

        await self._cleanup_connections(
            dead_connections
        )

    async def _cleanup_connections(
        self,
        dead_connections: list,
    ):

        for conn_type, key, ws in dead_connections:

            try:

                if conn_type == "session":

                    self.session_subscribers[
                        key
                    ].discard(ws)

                elif conn_type == "trace":

                    self.trace_subscribers[
                        key
                    ].discard(ws)

                elif conn_type == "review":

                    self.review_subscribers.discard(
                        ws
                    )

            except Exception:

                pass

    # ════════════════════════════════════════════════════════════════════════
    #  EVENT REPLAY
    # ════════════════════════════════════════════════════════════════════════

    async def get_session_buffer(
        self,
        session_id: str,
    ) -> list[dict]:

        return list(
            self.session_buffers[
                session_id
            ]
        )

    async def get_trace_buffer(
        self,
        trace_id: str,
    ) -> list[dict]:

        return list(
            self.trace_buffers[
                trace_id
            ]
        )

    # ════════════════════════════════════════════════════════════════════════
    #  STREAM REGISTRY
    # ════════════════════════════════════════════════════════════════════════

    async def register_stream(
        self,
        stream_id: str,
        metadata: dict,
    ):

        self.active_streams[
            stream_id
        ] = {
            "metadata": metadata,
            "started_at": (
                datetime.utcnow().isoformat()
            ),
        }

    async def unregister_stream(
        self,
        stream_id: str,
    ):

        self.active_streams.pop(
            stream_id,
            None
        )

    async def get_active_streams(
        self,
    ):

        return self.active_streams


# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL INSTANCE
# ══════════════════════════════════════════════════════════════════════════════

stream_manager = StreamManager()
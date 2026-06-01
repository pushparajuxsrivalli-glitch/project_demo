"""
MediGraph AI — WebSocket Routes
================================
Centralized realtime websocket layer.

Responsibilities
----------------
- Live trace streaming
- Live agent execution updates
- Workflow progress updates
- Token streaming
- Human review events
- Insurance workflow updates

Used by:
---------
- frontend/pages/trace_dashboard.py
- frontend/pages/medibot_chat.py
- frontend/pages/insurance_chat.py
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import (
    APIRouter,
    WebSocket,
    WebSocketDisconnect,
)

from backend.tracing.status_updater import (
    status_updater,
)

from backend.utils.auth import (
    try_decode_token,
)

log = logging.getLogger(
    "medigraph.websocket_routes"
)

router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  ACTIVE CONNECTIONS
# ══════════════════════════════════════════════════════════════════════════════

chat_connections: dict[
    str,
    list[WebSocket]
] = {}

trace_connections: dict[
    str,
    list[WebSocket]
] = {}

review_connections: list[
    WebSocket
] = []


# ══════════════════════════════════════════════════════════════════════════════
#  CHAT WEBSOCKET
# ══════════════════════════════════════════════════════════════════════════════

@router.websocket(
    "/chat/{session_id}"
)
async def websocket_chat(
    websocket: WebSocket,
    session_id: str,
):

    token = websocket.query_params.get(
        "token"
    )

    payload = (
        try_decode_token(token)
        if token
        else None
    )

    if not payload:

        await websocket.close(
            code=4001
        )

        return

    await websocket.accept()

    chat_connections.setdefault(
        session_id,
        []
    ).append(websocket)

    await status_updater.register_connection(
        session_id=session_id,
        websocket=websocket,
    )

    log.info(
        "Chat websocket connected | %s",
        session_id
    )

    try:

        while True:

            data = await asyncio.wait_for(
                websocket.receive_text(),
                timeout=60,
            )

            if data == "ping":

                await websocket.send_json({
                    "type": "pong"
                })

    except (
        WebSocketDisconnect,
        asyncio.TimeoutError,
    ):

        pass

    finally:

        connections = chat_connections.get(
            session_id,
            []
        )

        if websocket in connections:

            connections.remove(websocket)

        await status_updater.unregister_connection(
            session_id=session_id
        )

        log.info(
            "Chat websocket disconnected | %s",
            session_id
        )


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE WEBSOCKET
# ══════════════════════════════════════════════════════════════════════════════

@router.websocket(
    "/trace/{trace_id}"
)
async def websocket_trace(
    websocket: WebSocket,
    trace_id: str,
):

    token = websocket.query_params.get(
        "token"
    )

    payload = (
        try_decode_token(token)
        if token
        else None
    )

    if not payload:

        await websocket.close(
            code=4001
        )

        return

    await websocket.accept()

    trace_connections.setdefault(
        trace_id,
        []
    ).append(websocket)

    log.info(
        "Trace websocket connected | %s",
        trace_id
    )

    try:

        while True:

            data = await asyncio.wait_for(
                websocket.receive_text(),
                timeout=60,
            )

            if data == "ping":

                await websocket.send_json({
                    "type": "pong"
                })

    except (
        WebSocketDisconnect,
        asyncio.TimeoutError,
    ):

        pass

    finally:

        connections = trace_connections.get(
            trace_id,
            []
        )

        if websocket in connections:

            connections.remove(websocket)

        log.info(
            "Trace websocket disconnected | %s",
            trace_id
        )


# ══════════════════════════════════════════════════════════════════════════════
#  HUMAN REVIEW WEBSOCKET
# ══════════════════════════════════════════════════════════════════════════════

@router.websocket(
    "/reviews"
)
async def websocket_reviews(
    websocket: WebSocket,
):

    token = websocket.query_params.get(
        "token"
    )

    payload = (
        try_decode_token(token)
        if token
        else None
    )

    if not payload:

        await websocket.close(
            code=4001
        )

        return

    await websocket.accept()

    review_connections.append(
        websocket
    )

    log.info(
        "Review websocket connected"
    )

    try:

        while True:

            data = await asyncio.wait_for(
                websocket.receive_text(),
                timeout=60,
            )

            if data == "ping":

                await websocket.send_json({
                    "type": "pong"
                })

    except (
        WebSocketDisconnect,
        asyncio.TimeoutError,
    ):

        pass

    finally:

        if websocket in review_connections:

            review_connections.remove(
                websocket
            )

        log.info(
            "Review websocket disconnected"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  BROADCAST HELPERS
# ══════════════════════════════════════════════════════════════════════════════

async def broadcast_trace_update(
    trace_id: str,
    payload: dict,
):

    sockets = trace_connections.get(
        trace_id,
        []
    )

    dead = []

    for ws in sockets:

        try:

            await ws.send_json(
                payload
            )

        except Exception:

            dead.append(ws)

    for ws in dead:

        sockets.remove(ws)


async def broadcast_review_update(
    payload: dict,
):

    dead = []

    for ws in review_connections:

        try:

            await ws.send_json(
                payload
            )

        except Exception:

            dead.append(ws)

    for ws in dead:

        review_connections.remove(ws)
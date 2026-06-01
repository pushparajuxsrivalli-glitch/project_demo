"""
MediGraph AI — Medical Chat Routes
====================================
All endpoints related to the MediBot medical chat workflows.

Endpoints
---------
  POST /api/chat/session              — start a new chat session (creates trace)
  POST /api/chat/session/{sid}/message — send a message, triggers LangGraph workflow
  GET  /api/chat/session/{sid}        — get full session with messages + trace
  GET  /api/chat/sessions             — list all sessions for current patient
  GET  /api/chat/session/{sid}/trace  — get live workflow trace
  POST /api/chat/session/{sid}/close  — mark session complete
  WS   /api/chat/ws/{sid}             — WebSocket streaming for live agent output

Workflow types
--------------
  medical_general      — symptom chat (no document)
  medical_prescription — prescription analysis (requires document upload)
  medical_report       — lab / scan report diagnosis (requires document upload)
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, Field

from backend.database.db_manager import db
from backend.utils.auth import TokenPayload, get_current_patient

log = logging.getLogger("medigraph.chat")
router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
#  REQUEST / RESPONSE MODELS
# ══════════════════════════════════════════════════════════════════════════════

class StartSessionRequest(BaseModel):
    workflow_type: str = Field(
        "medical_general",
        description="medical_general | medical_prescription | medical_report",
    )


class SendMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    document_id: int | None = Field(
        None,
        description="DB id of an already-uploaded document to attach to this turn",
    )


class SessionResponse(BaseModel):
    session_id: str
    trace_id: str
    workflow_type: str
    status: str
    created_at: str


# ══════════════════════════════════════════════════════════════════════════════
#  ACTIVE WS CONNECTIONS  (in-memory; fine for single-process dev)
# ══════════════════════════════════════════════════════════════════════════════

_ws_connections: dict[str, list[WebSocket]] = {}


async def _broadcast(session_id: str, payload: dict) -> None:
    """Push a JSON payload to all WebSocket clients subscribed to a session."""
    sockets = _ws_connections.get(session_id, [])
    dead: list[WebSocket] = []
    for ws in sockets:
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        sockets.remove(ws)


# ══════════════════════════════════════════════════════════════════════════════
#  START SESSION
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/session",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a new MediBot chat session",
)
async def start_session(
    body: StartSessionRequest,
    current: TokenPayload = Depends(get_current_patient),
) -> SessionResponse:
    """
    Creates a ChatSession row, generates a trace_id, creates a TraceStatus row,
    and returns the session_id the client will use for subsequent messages.
    """
    valid_types = {"medical_general", "medical_prescription", "medical_report", "insurance_claim"}
    if body.workflow_type not in valid_types:
        raise HTTPException(
            status_code=422,
            detail=f"workflow_type must be one of {sorted(valid_types)}",
        )

    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    trace_id = f"TRC-{body.workflow_type[:3].upper()}-{uuid.uuid4().hex[:8].upper()}"

    # agent counts per workflow type
    agent_totals = {
        "medical_general": 10,
        "medical_prescription": 10,
        "medical_report": 10,
        "insurance_claim": 8,
    }

    session = await db.create_session(
        patient_db_id=patient.id,
        workflow_type=body.workflow_type,
        trace_id=trace_id,
        agents_total=agent_totals[body.workflow_type],
    )

    await db.create_trace(
        session_db_id=session.id,
        trace_id=trace_id,
        workflow_stage="initializing",
    )

    log.info("Started session %s (trace=%s) for %s", session.session_id, trace_id, current.sub)

    return SessionResponse(
        session_id=session.session_id,
        trace_id=trace_id,
        workflow_type=body.workflow_type,
        status=session.status,
        created_at=session.created_at.isoformat(),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SEND MESSAGE  (triggers workflow)
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/session/{session_id}/message",
    summary="Send a user message and trigger the medical workflow",
)
async def send_message(
    session_id: str,
    body: SendMessageRequest,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    """
    1. Persists the user message.
    2. Triggers the appropriate LangGraph workflow asynchronously.
    3. Returns an immediate acknowledgement — the actual AI response streams
       over the WebSocket connection or is polled via GET /session/{sid}.

    The workflow runs in a background task so this endpoint returns fast.
    """
    session = await db.get_session_by_session_id(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient or session.patient_id != patient.id:
        raise HTTPException(status_code=403, detail="Access denied")

    # persist user message
    msg = await db.add_message(
        session_db_id=session.id,
        sender="user",
        content=body.message,
    )

    # FIX: if the client didn't pass a document_id explicitly, check whether
    # the session already has an uploaded document (uploaded via /api/upload
    # before this message was sent) and attach it automatically.
    document_id = body.document_id
    if document_id is None:
        try:
            docs = await db.get_documents_for_session(session.id)
            if docs:
                # use the most recently uploaded document
                latest_doc = max(docs, key=lambda d: d.id)
                document_id = latest_doc.id
                log.info(
                    "Auto-attached document_id=%d to message for session %s",
                    document_id, session_id,
                )
        except Exception as _exc:
            log.warning("Could not auto-attach document for session %s: %s", session_id, _exc)

    # fire workflow in background (non-blocking)
    asyncio.create_task(
        _run_medical_workflow(
            session_db_id=session.id,
            session_id=session_id,
            patient_db_id=patient.id,
            workflow_type=session.workflow_type,
            user_message=body.message,
            document_id=document_id,
            trace_id=session.trace_id,
        )
    )

    return {
        "status": "accepted",
        "message_id": msg.id,
        "session_id": session_id,
        "info": "Workflow triggered. Connect to WS or poll GET /session/{id} for response.",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  WORKFLOW RUNNER  (background task)
# ══════════════════════════════════════════════════════════════════════════════

async def _run_medical_workflow(
    session_db_id: int,
    session_id: str,
    patient_db_id: int,
    workflow_type: str,
    user_message: str,
    document_id: int | None,
    trace_id: str | None,
) -> None:
    """
    Orchestrates the LangGraph medical workflow for the given session.
    Sends live trace events over WebSocket and writes all state to the DB.

    This stub calls the real LangGraph workflows once they are implemented.
    Each step is wrapped in try/except so a single agent failure does not
    crash the whole session.
    """
    try:
        # ── import workflows lazily to avoid circular imports ─────────────────
        from backend.workflows.medical_workflow import run_medical_workflow

        # ── Insurance claim: route to dedicated insurance workflow ────────────
        if workflow_type == "insurance_claim":
            from backend.workflows.insurance_workflow import run_insurance_workflow

            await db.reset_trace_steps(trace_id)
            await _broadcast(session_id, {"type": "trace_reset"})

            result = await run_insurance_workflow(
                session_db_id=session_db_id,
                patient_db_id=patient_db_id,
                claim_description=user_message,
                claim_type="reimbursement",
                document_id=document_id,
                trace_id=trace_id,
            )

            ai_reply = result.get("final_response", "Your claim has been received and is being processed.")

            # Append source document names from policy chunks
            policy_chunks = result.get("policy_chunks") or []
            if policy_chunks:
                seen_docs = []
                for chunk in policy_chunks:
                    if isinstance(chunk, dict):
                        pname = chunk.get("policy_name") or chunk.get("source") or ""
                        section = chunk.get("section") or ""
                        label = f"{pname} — {section}" if pname and section else (pname or section)
                        if label and label not in seen_docs:
                            seen_docs.append(label)
                if seen_docs:
                    ai_reply += "\n\n__SOURCES__:" + "||".join(seen_docs)

            await db.add_message(
                session_db_id=session_db_id,
                sender="assistant",
                content=ai_reply,
                agent_name="InsuranceBot",
            )

            routing = result.get("routing_decision", "manual_review")
            await db.complete_session(session_db_id=session_db_id, summary=result.get("summary"))
            await db.set_session_status(session_db_id, "completed")
            await db.update_trace_status(
                trace_id=trace_id,
                overall_status="completed",
                routing_decision=routing,
            )
            await _broadcast(session_id, {
                "type": "ai_response",
                "content": ai_reply,
                "routing_decision": routing,
            })
            return

        # ── Reset trace for this new workflow run ────────────────────────────
        await db.reset_trace_steps(trace_id)
        await _broadcast(session_id, {"type": "trace_reset"})

        # ── Run LangGraph workflow (streams per-node trace events live) ───────
        async def _ws_broadcast(payload: dict) -> None:
            """Pass-through so medical_workflow can push WS events without importing chat_routes."""
            await _broadcast(session_id, payload)

        result = await run_medical_workflow(
            session_db_id=session_db_id,
            patient_db_id=patient_db_id,
            workflow_type=workflow_type,
            user_message=user_message,
            document_id=document_id,
            trace_id=trace_id,
            step_callback=_ws_broadcast,
        )

        # ── Persist AI response ───────────────────────────────────────────────
        ai_reply = result.get("final_response", "Workflow completed.")
        await db.add_message(
            session_db_id=session_db_id,
            sender="assistant",
            content=ai_reply,
            agent_name="MediBot",
            latency_ms=result.get("total_latency_ms"),
        )

        # ── Complete session ──────────────────────────────────────────────────
        routing = result.get("routing_decision", "normal_flow")
        final_status = {
            "emergency":      "emergency",
            "doctor_review":  "pending_doctor",
            "normal_flow":    "completed",
        }.get(routing, "completed")

        await db.complete_session(
            session_db_id=session_db_id,
            summary=result.get("summary"),
            groq_confidence=result.get("groq_confidence"),
            cohere_confidence=result.get("cohere_confidence"),
            final_confidence=result.get("final_confidence"),
        )
        await db.set_session_status(session_db_id, final_status)
        await db.update_trace_status(
            trace_id=trace_id,
            overall_status="completed",
            routing_decision=routing,
        )

        # ── Broadcast final trace state so frontend can persist it ──────────
        final_steps = await db.get_trace_steps(trace_id)
        await _broadcast(session_id, {
            "type": "trace_complete",
            "steps": final_steps,
            "routing_decision": routing,
            "overall_status": "completed",
        })

        # ── Broadcast final response over WS ──────────────────────────────────
        await _broadcast(session_id, {
            "type": "ai_response",
            "content": ai_reply,
            "routing_decision": routing,
            "groq_confidence": result.get("groq_confidence"),
            "cohere_confidence": result.get("cohere_confidence"),
            "final_confidence": result.get("final_confidence"),
        })

    except Exception as exc:
        log.exception("Workflow error for session %s: %s", session_id, exc)
        await db.set_session_status(session_db_id, "failed")
        await db.update_trace_status(trace_id=trace_id, overall_status="failed")
        error_reply = "⚠️ We encountered an issue processing your request. Please try again in a moment."
        await db.add_message(
            session_db_id=session_db_id,
            sender="assistant",
            content=error_reply,
            agent_name="System",
        )
        await _broadcast(session_id, {
            "type": "error",
            "message": error_reply,
        })


# ══════════════════════════════════════════════════════════════════════════════
#  GET SESSION
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}",
    summary="Get full session detail — messages, trace, documents",
)
async def get_session(
    session_id: str,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    """
    Returns the complete session object including:
    - all messages in chronological order
    - the current trace steps
    - any uploaded documents
    """
    session = await db.get_session_by_session_id(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Access control: patients can only see their own sessions;
    # doctors/admins can see any session belonging to an assigned patient.
    if current.role == "patient":
        patient = await db.get_patient_by_patient_id(current.sub)
        if not patient or session.patient_id != patient.id:
            raise HTTPException(status_code=403, detail="Access denied")
    else:
        user = await db.get_user_by_username(current.sub)
        if not user:
            raise HTTPException(status_code=403, detail="Access denied")
        assigned = await db.get_patients_for_user(user.id)
        assigned_ids = {p.id for p in assigned}
        if session.patient_id not in assigned_ids:
            raise HTTPException(status_code=403, detail="Access denied")

    messages = await db.get_messages(session.id)
    docs = await db.get_documents_for_session(session.id)
    trace_steps = await db.get_trace_steps(session.trace_id) if session.trace_id else []

    return {
        "session_id": session.session_id,
        "workflow_type": session.workflow_type,
        "status": session.status,
        "trace_id": session.trace_id,
        "current_agent": session.current_agent,
        "agents_total": session.agents_total,
        "agents_completed": session.agents_completed,
        "groq_confidence": session.groq_confidence,
        "cohere_confidence": session.cohere_confidence,
        "final_confidence": session.final_confidence,
        "summary": session.summary,
        "created_at": session.created_at.isoformat(),
        "completed_at": session.completed_at.isoformat() if session.completed_at else None,
        "messages": [
            {
                "id": m.id,
                "sender": m.sender,
                "content": m.content,
                "agent_name": m.agent_name,
                "timestamp": m.timestamp.isoformat(),
            }
            for m in messages
        ],
        "documents": [
            {
                "id": d.id,
                "filename": d.original_filename,
                "doc_type": d.doc_type,
                "ocr_status": d.ocr_status,
                "uploaded_at": d.uploaded_at.isoformat(),
            }
            for d in docs
        ],
        "trace_steps": trace_steps,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  LIST SESSIONS
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/sessions",
    summary="List MediBot sessions — patients see their own; doctors/admins see all assigned patients",
)
async def list_sessions(
    workflow_type: str | None = None,
    limit: int = 50,
    patient_id: str | None = None,   # optional filter for doctor/admin views
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    """
    - Patient role: returns all sessions for the logged-in patient.
    - Doctor / Admin role: returns sessions for all assigned patients
      (optionally filtered by patient_id query param).
    """
    def _serialize(s: Any) -> dict:
        return {
            "session_id": s.session_id,
            "workflow_type": s.workflow_type,
            "status": s.status,
            "final_confidence": s.final_confidence,
            "agents_completed": s.agents_completed,
            "agents_total": s.agents_total,
            "summary": s.summary,
            "created_at": s.created_at.isoformat(),
            "completed_at": s.completed_at.isoformat() if s.completed_at else None,
        }

    # ── Patient path ──────────────────────────────────────────────────────────
    if current.role == "patient":
        patient = await db.get_patient_by_patient_id(current.sub)
        if not patient:
            raise HTTPException(status_code=404, detail="Patient record not found")
        sessions = await db.get_sessions_for_patient(
            patient_db_id=patient.id,
            workflow_type=workflow_type,
            limit=limit,
        )
        return {"total": len(sessions), "sessions": [_serialize(s) for s in sessions]}

    # ── Doctor / Admin path ───────────────────────────────────────────────────
    user = await db.get_user_by_username(current.sub)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    assigned_patients = await db.get_patients_for_user(user.id)

    # optional single-patient filter
    if patient_id:
        assigned_patients = [p for p in assigned_patients if p.patient_id == patient_id]

    all_sessions: list[Any] = []
    for p in assigned_patients:
        pt_sessions = await db.get_sessions_for_patient(
            patient_db_id=p.id,
            workflow_type=workflow_type,
            limit=limit,
        )
        for s in pt_sessions:
            row = _serialize(s)
            row["patient_id"] = p.patient_id
            row["patient_name"] = p.name
            all_sessions.append(row)

    # newest first
    all_sessions.sort(key=lambda x: x["created_at"], reverse=True)
    all_sessions = all_sessions[:limit]

    return {"total": len(all_sessions), "sessions": all_sessions}


# ══════════════════════════════════════════════════════════════════════════════
#  GET TRACE
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/trace",
    summary="Get the live workflow trace for a session",
)
async def get_trace(
    session_id: str,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, Any]:
    """
    Returns the full step-by-step execution trace for the session.
    Used by the frontend to render the live ✔ / ⏳ / ✗ trace panel.
    """
    session = await db.get_session_by_session_id(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient or session.patient_id != patient.id:
        raise HTTPException(status_code=403, detail="Access denied")

    trace = await db.get_trace_by_trace_id(session.trace_id) if session.trace_id else None
    steps = await db.get_trace_steps(session.trace_id) if session.trace_id else []

    return {
        "trace_id": session.trace_id,
        "session_id": session_id,
        "workflow_stage": trace.workflow_stage if trace else None,
        "overall_status": trace.overall_status if trace else "unknown",
        "current_agent": trace.current_agent if trace else None,
        "routing_decision": trace.routing_decision if trace else None,
        "steps": steps,
        "updated_at": trace.updated_at.isoformat() if trace else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CLOSE SESSION
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/session/{session_id}/close",
    summary="Mark a session as complete",
)
async def close_session(
    session_id: str,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    session = await db.get_session_by_session_id(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    patient = await db.get_patient_by_patient_id(current.sub)
    if not patient or session.patient_id != patient.id:
        raise HTTPException(status_code=403, detail="Access denied")

    await db.set_session_status(session.id, "completed")
    log.info("Session %s closed by patient %s", session_id, current.sub)

    # ── Update patient About Me from this session's chat messages ────────────
    try:
        from backend.memory.persistent_memory import persistent_mem
        messages = await db.get_messages(session.id)
        msg_dicts = [{"sender": m.sender, "content": m.content} for m in messages]
        await persistent_mem.update_about_me_from_chat(current.sub, msg_dicts)
    except Exception as _exc:
        log.warning("about_me update failed for session %s: %s", session_id, _exc)

    return {"status": "ok", "session_id": session_id}


# ══════════════════════════════════════════════════════════════════════════════
#  DELETE SESSION
# ══════════════════════════════════════════════════════════════════════════════

@router.delete(
    "/session/{session_id}",
    summary="Delete a chat session and all its messages",
)
async def delete_session(
    session_id: str,
    current: TokenPayload = Depends(get_current_patient),
) -> dict[str, str]:
    """
    Hard-deletes a session and its messages.
    Patients can only delete their own sessions.
    """
    session = await db.get_session_by_session_id(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if current.role == "patient":
        patient = await db.get_patient_by_patient_id(current.sub)
        if not patient or session.patient_id != patient.id:
            raise HTTPException(status_code=403, detail="Access denied")

    await db.delete_session(session.id)
    log.info("Session %s deleted by %s", session_id, current.sub)
    return {"status": "deleted", "session_id": session_id}


# ══════════════════════════════════════════════════════════════════════════════
#  WEBSOCKET — LIVE STREAMING
# ══════════════════════════════════════════════════════════════════════════════

@router.websocket("/ws/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str) -> None:
    """
    WebSocket endpoint for live agent output streaming.

    The client connects here after calling POST /session/{sid}/message.
    The server pushes JSON frames as each workflow agent completes:

      {"type": "trace_update", "agent": "...", "stage": "...", "status": "done"}
      {"type": "ai_response",  "content": "...", "final_confidence": 91.0}
      {"type": "error",        "message": "..."}

    Auth: pass the access token as a query param:
      ws://host/api/chat/ws/{session_id}?token=<access_token>
    """
    from backend.utils.auth import decode_token as try_decode_token

    # authenticate via query param token
    token = websocket.query_params.get("token")
    payload = try_decode_token(token) if token else None
    if not payload:
        await websocket.close(code=4001)
        return

    await websocket.accept()
    log.info("WS connected — session %s patient %s", session_id, payload.sub)

    # register connection
    _ws_connections.setdefault(session_id, []).append(websocket)

    try:
        while True:
            # keep connection alive; client can send pings
            data = await asyncio.wait_for(websocket.receive_text(), timeout=60)
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    finally:
        conns = _ws_connections.get(session_id, [])
        if websocket in conns:
            conns.remove(websocket)
        log.info("WS disconnected — session %s", session_id)

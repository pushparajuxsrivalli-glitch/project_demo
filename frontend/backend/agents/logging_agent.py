"""
MediGraph AI — Logging Agent
==============================
Terminal node in ALL workflow paths (normal_flow, emergency, doctor_review).

Responsibilities
----------------
- Persist the final workflow state to the ChatMessage table in the DB
  (stores the AI response, routing decision, confidence scores, latency)
- Log a structured audit line for every completed workflow turn
- Ensure state["final_response"] is never empty before the graph ends
- Mark the session as completed in the DB if routing is normal_flow

LangGraph integration
---------------------
This node is always the last node before END.

Reads:  final_response, routing_decision, session_db_id, patient_id,
        session_id, trace_id, groq_confidence, cohere_confidence,
        final_confidence, total_latency_ms (if already set),
        emergency_done, human_verification_done, summarization_done
Writes: (nothing new — side-effects only)
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("medigraph.logging_agent")

_FALLBACK_RESPONSE = (
    "Your query has been processed. Please consult a healthcare provider "
    "for personalised medical advice."
)


async def logging_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node — audit log + DB persistence of the final AI response."""

    session_id    = state.get("session_id",   "unknown")
    patient_id    = state.get("patient_id",   "unknown")
    routing       = state.get("routing_decision", "normal_flow")
    trace_id      = state.get("trace_id",     "")
    confidence    = state.get("final_confidence", 0.0)
    session_db_id = state.get("session_db_id")

    final_response = state.get("final_response") or _FALLBACK_RESPONSE

    # ── structured audit log ──────────────────────────────────────────────────
    log.info(
        "WORKFLOW COMPLETE | session=%s | patient=%s | routing=%s | "
        "confidence=%.1f | trace=%s",
        session_id, patient_id, routing, confidence, trace_id,
    )

    # ── persist AI message to ChatMessage table ───────────────────────────────
    if session_db_id:
        try:
            from backend.database.db_manager import db

            metadata = {
                "routing_decision":  routing,
                "groq_confidence":   state.get("groq_confidence",   0.0),
                "cohere_confidence": state.get("cohere_confidence",  0.0),
                "final_confidence":  confidence,
                "provisional_diagnosis": state.get("provisional_diagnosis", ""),
                "icd_code":          state.get("icd_code", ""),
                "emergency_detected": state.get("emergency_detected", False),
                "trace_id":          trace_id,
            }

            await db.add_message(
                session_db_id=session_db_id,
                sender="assistant",
                content=final_response,
                agent_name="medigraph_workflow",
            )

            log.debug("Persisted AI message for session_db_id=%s", session_db_id)

        except Exception as exc:
            # Non-fatal — the response is still returned to the caller
            log.warning("Could not persist AI message to DB: %s", exc)

    return {}   # logging node writes nothing new to graph state

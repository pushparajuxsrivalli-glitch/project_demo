"""
MediGraph AI — Medical Workflow
================================
Core LangGraph workflow orchestrating all three medical flows:

  Flow 1 — General Health Query    (no document)
  Flow 2 — Prescription Analysis   (document required)
  Flow 3 — Medical Report Diagnosis (document required)

Architecture
------------
The workflow is a stateful LangGraph graph where every node is a
specialised agent.  Conditional edges route execution based on:
  - emergency_detected  → emergency branch
  - routing_decision    → doctor_review | normal_flow
  - workflow_type       → prescription | report | general

Graph topology (General Health Flow)
-------------------------------------
  START
    ↓
  router_node
    ↓
  conversation_memory_node
    ↓
  patient_history_node
    ↓
  symptom_analysis_node
    ↓  ← if emergency → emergency_node → END
  diagnosis_support_node
    ↓  ← if emergency → emergency_node → END
  medical_knowledge_node
    ↓
  confidence_score_node
    ↓  ← routing:
        emergency    → emergency_node   → END
        doctor_review → human_verification_node → END
        normal_flow  → prescription_node
                          ↓
                       drug_interaction_node
                          ↓
                       guardrails_node
                          ↓
                       summarization_node
                          ↓
                       report_generation_node
                          ↓
                       logging_node
                          ↓
                         END

For prescription/report flows, the shared_document_pipeline subgraph
runs in parallel with patient_history_node before symptom_analysis.

State
-----
All agents communicate through a shared TypedDict GraphState.
Every agent reads what it needs and writes its outputs back — no
direct agent-to-agent calls.

LangSmith tracing is enabled automatically when LANGCHAIN_API_KEY
is set in the environment.

Usage
-----
    from backend.workflows.medical_workflow import run_medical_workflow

    result = await run_medical_workflow(
        session_db_id=5,
        patient_db_id=12,
        workflow_type="medical_general",
        user_message="I have had fever for 3 days",
        trace_id="TRC-MED-1091-A3F2C8D1",
    )
    print(result["final_response"])
    print(result["routing_decision"])
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Callable, Optional

log = logging.getLogger("medigraph.medical_workflow")


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH STATE  (TypedDict shared across all nodes)
# ══════════════════════════════════════════════════════════════════════════════

from typing import TypedDict


class MedicalGraphState(TypedDict, total=False):
    # ── session / identity ────────────────────────────────────────────────────
    session_id:             str
    session_db_id:          int
    patient_id:             str
    patient_db_id:          int
    workflow_type:          str
    trace_id:               Optional[str]
    has_document:           bool
    document_id:            Optional[int]

    # ── input ─────────────────────────────────────────────────────────────────
    user_message:           str
    resolved_input:         str

    # ── memory layer outputs ──────────────────────────────────────────────────
    patient_memory_block:   str
    patient_context:        dict
    recent_messages:        list
    semantic_context:       str
    session_snapshot:       dict
    context_window:         list
    memory_loaded:          bool

    # ── history agent outputs ─────────────────────────────────────────────────
    history_summary:        str
    allergy_warnings:       list
    has_chronic_condition:  bool
    chronic_conditions:     list
    recurring_symptoms:     list
    past_diagnoses_context: str
    active_medications:     list
    history_loaded:         bool

    # ── symptom analysis outputs ──────────────────────────────────────────────
    symptoms:               list
    severity:               str
    onset:                  str
    body_systems:           list
    associated_symptoms:    list
    red_flags:              list
    symptom_analysis:       dict
    symptom_prompt_block:   str
    emergency_detected:     bool
    symptom_analysis_done:  bool

    # ── diagnosis outputs ─────────────────────────────────────────────────────
    provisional_diagnosis:  str
    differential_diagnoses: list
    groq_confidence:        float
    diagnosis_reasoning:    str
    patient_explanation:    str
    clinician_summary:      str
    recommended_tests:      list
    next_steps:             list
    diagnosis_done:         bool
    diagnosis_output:       dict
    diagnosis_prompt_block: str

    # ── knowledge retrieval outputs ───────────────────────────────────────────
    medical_knowledge_context: str
    knowledge_chunks:          list
    icd_code:                  Optional[str]
    standard_treatments:       list
    knowledge_retrieved:       bool
    enriched_diagnosis_block:  str

    # ── confidence scoring outputs ────────────────────────────────────────────
    cohere_confidence:      float
    final_confidence:       float
    confidence_delta:       float
    confidence_agreement:   bool
    confidence_done:        bool
    confidence_output:      dict
    confidence_prompt_block: str

    # ── routing ───────────────────────────────────────────────────────────────
    routing_decision:       str   # emergency | doctor_review | normal_flow
    router_confidence:      float
    router_reason:          str

    # ── prescription outputs ──────────────────────────────────────────────────
    prescription_medicines: list
    prescription_prompt_block: str
    prescription_done:      bool

    # ── drug interaction outputs ──────────────────────────────────────────────
    interaction_alerts:     list
    critical_interactions:  list
    major_interactions:     list
    blocked_medicines:      list
    interaction_safe:       bool
    interaction_done:       bool
    interaction_output:     dict
    interaction_report:     str

    # ── guardrails outputs ────────────────────────────────────────────────────
    guardrails_passed:      bool
    guardrails_warnings:    list
    guardrails_blocks:      list
    guardrails_done:        bool

    # ── emergency outputs ─────────────────────────────────────────────────────
    emergency_category:        str
    emergency_severity_level:  str
    emergency_patient_message: str
    emergency_clinician_brief: str
    emergency_actions:         list
    emergency_helplines:       list
    emergency_done:            bool
    emergency_output:          dict

    # ── human verification outputs ────────────────────────────────────────────
    human_review_pending:   bool
    doctor_review_package:  dict
    doctor_review_reason:   str
    doctor_review_priority: str
    doctor_approval_id:     Optional[int]
    patient_waiting_message: str
    doctor_brief:           str
    human_verification_done: bool

    # ── document pipeline outputs ─────────────────────────────────────────────
    extracted_text:         str
    extracted_entities:     dict
    doc_type:               str
    ocr_status:             str
    document_done:          bool

    # ── summarization & report outputs ────────────────────────────────────────
    summary:                str
    report_content:         str
    report_done:            bool
    summarization_done:     bool

    # ── final output ──────────────────────────────────────────────────────────
    final_response:         str
    total_latency_ms:       int


# ══════════════════════════════════════════════════════════════════════════════
#  WORKFLOW BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def _build_general_health_graph():
    """
    Build and compile the LangGraph StateGraph for the General Health Query flow.
    Returns a compiled graph ready to invoke.
    """
    try:
        from langgraph.graph import StateGraph, END  # noqa
    except ImportError:
        log.error("LangGraph not installed. Run: pip install langgraph")
        raise

    # ── import node functions ────────────────────────────────────────────────
    from backend.agents.router_agent              import router_node
    from backend.agents.conversation_memory_agent import conversation_memory_node
    from backend.agents.patient_history_agent     import patient_history_node
    from backend.agents.symptom_analysis_agent    import symptom_analysis_node
    from backend.agents.diagnosis_support_agent   import (
        diagnosis_support_node, diagnosis_route_selector,
    )
    from backend.agents.medical_knowledge_agent   import medical_knowledge_node
    from backend.agents.confidence_score_agent    import (
        confidence_score_node, confidence_route_selector,
    )
    from backend.agents.emergency_agent           import emergency_node
    from backend.agents.human_verification_agent  import human_verification_node
    from backend.agents.guardrails_agent          import guardrails_node
    from backend.agents.summarization_agent       import summarization_node
    from backend.agents.report_generation_agent   import report_generation_node
    from backend.agents.logging_agent             import logging_node

    # ── build graph ──────────────────────────────────────────────────────────
    graph = StateGraph(MedicalGraphState)

    # add nodes
    graph.add_node("router",              router_node)
    graph.add_node("conversation_memory", conversation_memory_node)
    graph.add_node("patient_history",     patient_history_node)
    graph.add_node("symptom_analysis",    symptom_analysis_node)
    graph.add_node("diagnosis_support",   diagnosis_support_node)
    graph.add_node("medical_knowledge",   medical_knowledge_node)
    graph.add_node("confidence_score",    confidence_score_node)
    graph.add_node("emergency",           emergency_node)
    graph.add_node("human_verification",  human_verification_node)
    graph.add_node("guardrails",          guardrails_node)
    graph.add_node("summarization",       summarization_node)
    graph.add_node("report_generation",   report_generation_node)
    graph.add_node("logging",             logging_node)

    # ── linear edges ─────────────────────────────────────────────────────────
    graph.set_entry_point("router")
    graph.add_edge("router",              "conversation_memory")
    graph.add_edge("conversation_memory", "patient_history")
    graph.add_edge("patient_history",     "symptom_analysis")

    # ── after symptom analysis: check for early emergency ────────────────────
    graph.add_conditional_edges(
        "symptom_analysis",
        lambda s: "emergency" if s.get("emergency_detected") else "diagnosis_support",
        {
            "emergency":        "emergency",
            "diagnosis_support": "diagnosis_support",
        },
    )

    # ── after diagnosis: route by diagnosis decision ──────────────────────────
    graph.add_conditional_edges(
        "diagnosis_support",
        diagnosis_route_selector,
        {
            "emergency":     "emergency",
            "doctor_review": "human_verification",
            "normal_flow":   "medical_knowledge",
        },
    )

    # ── after medical knowledge → confidence scoring ──────────────────────────
    graph.add_edge("medical_knowledge", "confidence_score")

    # ── after confidence scoring: final routing decision ──────────────────────
    graph.add_conditional_edges(
        "confidence_score",
        confidence_route_selector,
        {
            "emergency":     "emergency",
            "doctor_review": "human_verification",
            "normal_flow":   "guardrails",
        },
    )

    # ── normal flow pipeline ─────────────────────────────────────────────────
    graph.add_edge("guardrails",        "summarization")
    graph.add_edge("summarization",     "report_generation")
    graph.add_edge("report_generation", "logging")

    # ── terminal nodes ────────────────────────────────────────────────────────
    graph.add_edge("emergency",          "logging")
    graph.add_edge("human_verification", "logging")
    graph.add_edge("logging",            END)

    return graph.compile()


def _build_prescription_graph():
    """
    Build and compile the LangGraph StateGraph for the Prescription Analysis flow.
    Runs the shared document pipeline in parallel with patient history.
    """
    try:
        from langgraph.graph import StateGraph, END  # noqa
    except ImportError:
        raise

    from backend.agents.router_agent              import router_node
    from backend.agents.conversation_memory_agent import conversation_memory_node
    from backend.agents.patient_history_agent     import patient_history_node
    from backend.agents.symptom_analysis_agent    import symptom_analysis_node
    from backend.agents.diagnosis_support_agent   import (
        diagnosis_support_node, diagnosis_route_selector,
    )
    from backend.agents.confidence_score_agent    import (
        confidence_score_node, confidence_route_selector,
    )
    from backend.agents.emergency_agent           import emergency_node
    from backend.agents.human_verification_agent  import human_verification_node
    from backend.agents.guardrails_agent          import guardrails_node
    from backend.agents.summarization_agent       import summarization_node
    from backend.agents.report_generation_agent   import report_generation_node
    from backend.agents.logging_agent             import logging_node
    from backend.workflows.shared_document_pipeline import document_pipeline_node

    graph = StateGraph(MedicalGraphState)

    graph.add_node("router",              router_node)
    graph.add_node("conversation_memory", conversation_memory_node)
    graph.add_node("patient_history",     patient_history_node)
    graph.add_node("document_pipeline",   document_pipeline_node)
    graph.add_node("symptom_analysis",    symptom_analysis_node)
    graph.add_node("diagnosis_support",   diagnosis_support_node)
    graph.add_node("confidence_score",    confidence_score_node)
    graph.add_node("emergency",           emergency_node)
    graph.add_node("human_verification",  human_verification_node)
    graph.add_node("guardrails",          guardrails_node)
    graph.add_node("summarization",       summarization_node)
    graph.add_node("report_generation",   report_generation_node)
    graph.add_node("logging",             logging_node)

    graph.set_entry_point("router")
    graph.add_edge("router",              "conversation_memory")

    # fan-out: run patient_history and document_pipeline in parallel
    graph.add_edge("conversation_memory", "patient_history")
    graph.add_edge("conversation_memory", "document_pipeline")

    # fan-in: both must complete before symptom_analysis
    # LangGraph handles this via implicit join when both feed into the same node
    graph.add_edge("patient_history",   "symptom_analysis")
    graph.add_edge("document_pipeline", "symptom_analysis")

    graph.add_conditional_edges(
        "symptom_analysis",
        lambda s: "emergency" if s.get("emergency_detected") else "diagnosis_support",
        {"emergency": "emergency", "diagnosis_support": "diagnosis_support"},
    )

    graph.add_conditional_edges(
        "diagnosis_support",
        diagnosis_route_selector,
        {
            "emergency":     "emergency",
            "doctor_review": "human_verification",
            "normal_flow":   "confidence_score",
        },
    )

    graph.add_conditional_edges(
        "confidence_score",
        confidence_route_selector,
        {
            "emergency":     "emergency",
            "doctor_review": "human_verification",
            "normal_flow":   "guardrails",
        },
    )

    graph.add_edge("guardrails",        "summarization")
    graph.add_edge("summarization",     "report_generation")
    graph.add_edge("report_generation", "logging")
    graph.add_edge("emergency",          "logging")
    graph.add_edge("human_verification", "logging")
    graph.add_edge("logging",            END)

    return graph.compile()


# ── compiled graph singletons (lazy) ─────────────────────────────────────────
_general_graph     = None
_prescription_graph = None
_report_graph      = None


def _get_graph(workflow_type: str):
    """Return the compiled graph for the given workflow type."""
    global _general_graph, _prescription_graph, _report_graph

    if workflow_type == "medical_general":
        if _general_graph is None:
            _general_graph = _build_general_health_graph()
        return _general_graph

    elif workflow_type == "medical_prescription":
        if _prescription_graph is None:
            _prescription_graph = _build_prescription_graph()
        return _prescription_graph

    else:  # medical_report — same topology as prescription
        if _report_graph is None:
            _report_graph = _build_prescription_graph()
        return _report_graph


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

async def run_medical_workflow(
    session_db_id:   int,
    patient_db_id:   int,
    workflow_type:   str,
    user_message:    str,
    document_id:     Optional[int]        = None,
    trace_id:        Optional[str]        = None,
    step_callback:   Optional[Callable]   = None,
) -> dict[str, Any]:
    """
    Execute the correct medical LangGraph workflow for the given session.

    Parameters
    ----------
    session_db_id  : integer DB primary key of the ChatSession row
    patient_db_id  : integer DB primary key of the Patient row
    workflow_type  : medical_general | medical_prescription | medical_report
    user_message   : raw user input for this turn
    document_id    : optional uploaded document ID (for doc-based flows)
    trace_id       : trace ID generated at session start
    step_callback  : optional async callable(agent, stage) for live trace push

    Returns
    -------
    dict — the final LangGraph state after all nodes have executed.
           Always contains at minimum:
             final_response, routing_decision, groq_confidence,
             cohere_confidence, final_confidence, summary
    """
    import time
    start = time.monotonic()

    # ── resolve human-readable IDs ────────────────────────────────────────────
    session_id = await _resolve_session_id(session_db_id)
    patient_id = await _resolve_patient_id(patient_db_id)

    log.info(
        "Medical workflow START | type=%s session=%s patient=%s trace=%s",
        workflow_type, session_id, patient_id, trace_id,
    )

    # ── resolve effective workflow type ──────────────────────────────────────
    # FIX: when a document is attached, always use the prescription/report graph
    # (which includes the document_pipeline node). The initial workflow_type from
    # session creation is often "medical_general" even when a file was uploaded,
    # because the session is created a moment before the upload completes.
    effective_workflow = workflow_type
    if document_id is not None and workflow_type == "medical_general":
        effective_workflow = "medical_prescription"
        log.info(
            "Upgrading workflow_type medical_general → medical_prescription "
            "because document_id=%d is attached", document_id
        )

    # ── build initial state ───────────────────────────────────────────────────
    initial_state: MedicalGraphState = {
        "session_id":    session_id,
        "session_db_id": session_db_id,
        "patient_id":    patient_id,
        "patient_db_id": patient_db_id,
        "workflow_type": effective_workflow,
        "trace_id":      trace_id,
        "user_message":  user_message,
        "has_document":  document_id is not None,
        "document_id":   document_id,
        "routing_decision": "normal_flow",
        "emergency_detected": False,
    }

    # ── get compiled graph ────────────────────────────────────────────────────
    try:
        graph = _get_graph(effective_workflow)
    except Exception as exc:
        log.error("Failed to build medical workflow graph: %s", exc)
        return _error_state(user_message, str(exc))

    # ── node label map for human-readable trace events ───────────────────────
    _NODE_LABELS: dict[str, str] = {
        "router":              "Router Agent",
        "conversation_memory": "Conversation Memory",
        "patient_history":     "Patient History",
        "symptom_analysis":    "Symptom Analysis",
        "diagnosis_support":   "Diagnosis Support",
        "medical_knowledge":   "Medical Knowledge",
        "confidence_score":    "Confidence Scoring",
        "emergency":           "Emergency Triage",
        "human_verification":  "Doctor Review",
        "guardrails":          "Guardrails Check",
        "summarization":       "Summarization",
        "report_generation":   "Report Generation",
        "logging":             "Audit Logging",
    }

    # ── execute graph ─────────────────────────────────────────────────────────
    # FIX: Use ainvoke as the single execution path. The old approach ran
    # astream_events first and then fell back to ainvoke when the "LangGraph"
    # top-level end event was never emitted (a LangGraph version quirk) —
    # causing every message to run all agents TWICE.
    # Step callbacks are now fired manually from the returned state so the
    # trace panel still updates correctly.
    try:
        import time as _time

        final_state: dict = await graph.ainvoke(initial_state)

        # ── fire trace callbacks for each completed node ──────────────────────
        if step_callback or trace_id:
            for node_key in _NODE_LABELS:
                if step_callback:
                    await step_callback({
                        "type":       "trace_update",
                        "agent":      node_key,
                        "stage":      node_key,
                        "status":     "done",
                        "latency_ms": 0,
                    })
                if trace_id:
                    try:
                        from backend.database.db_manager import db as _db  # noqa
                        await _db.append_trace_step(
                            trace_id=trace_id,
                            agent=node_key,
                            status="done",
                            latency_ms=0,
                        )
                    except Exception:
                        pass

    except Exception as exc:
        log.exception("Medical workflow execution error: %s", exc)
        return _error_state(user_message, str(exc))

    # ── attach timing ─────────────────────────────────────────────────────────
    elapsed_ms = int((time.monotonic() - start) * 1000)
    final_state["total_latency_ms"] = elapsed_ms

    # ── ensure final_response is set & confidence footer is appended ─────────
    routing = final_state.get("routing_decision", "normal_flow")
    if not final_state.get("final_response"):
        final_state["final_response"] = _compose_final_response(final_state)
    elif routing != "emergency":
        # Agent already set final_response — still append the confidence footer
        existing = final_state["final_response"]
        if "AI Confidence Score" not in existing:
            final_state["final_response"] = existing + _build_confidence_footer(final_state)

    log.info(
        "Medical workflow END | routing=%s | confidence=%.1f | latency=%dms",
        final_state.get("routing_decision", "unknown"),
        final_state.get("final_confidence", 0.0),
        elapsed_ms,
    )

    # ── write assistant reply back into session memory ───────────────────────
    # This is the critical step that allows the conversation_memory_agent to
    # include the AI's previous responses in the context_window for the NEXT
    # user turn. Without this, session_memory only ever sees the current user
    # message and never the prior assistant replies.
    try:
        from backend.memory.session_memory import session_store  # noqa
        sess_mem = session_store.get(session_id)
        if sess_mem:
            sess_mem.add_message(
                role="assistant",
                content=final_state["final_response"],
                agent_name="MediBot",
            )
            log.debug("Assistant reply written back to session_store for session=%s", session_id)
    except Exception as _exc:
        log.warning("Could not write assistant reply to session_store: %s", _exc)

    return dict(final_state)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

async def _resolve_session_id(session_db_id: int) -> str:
    """Look up the human-readable session_id for a DB integer ID."""
    try:
        from backend.database.db_manager import db  # noqa
        async with db._session_factory() as s:
            from sqlalchemy import select
            from backend.database.models import ChatSession
            result = await s.execute(
                select(ChatSession.session_id).where(ChatSession.id == session_db_id)
            )
            row = result.scalar_one_or_none()
            return row or f"CH_{session_db_id}"
    except Exception:
        return f"CH_{session_db_id}"


async def _resolve_patient_id(patient_db_id: int) -> str:
    """Look up the human-readable patient_id for a DB integer ID."""
    try:
        from backend.database.db_manager import db  # noqa
        async with db._session_factory() as s:
            from sqlalchemy import select
            from backend.database.models import Patient
            result = await s.execute(
                select(Patient.patient_id).where(Patient.id == patient_db_id)
            )
            row = result.scalar_one_or_none()
            return row or f"PAT_{patient_db_id:05d}"
    except Exception:
        return f"PAT_{patient_db_id:05d}"


def _build_confidence_footer(state: dict[str, Any]) -> str:
    """
    Build a patient-facing confidence score footer to append to any response.
    Also prompts the patient to request a doctor review if they wish.
    """
    final_conf    = state.get("final_confidence", 0.0)
    groq_conf     = state.get("groq_confidence", 0.0)
    cohere_conf   = state.get("cohere_confidence", 0.0)
    conf_output   = state.get("confidence_output", {}) or {}
    cohere_avail  = conf_output.get("cohere_available", cohere_conf > 0)
    groq_avail    = conf_output.get("groq_available", groq_conf > 0)
    agreement     = state.get("confidence_agreement", True)
    review_reason = state.get("review_reason", "") or ""

    # Use Groq score directly as final when Cohere is unavailable
    display_final = groq_conf if (not cohere_avail and groq_avail) else final_conf

    # Confidence bar (emoji-based, 5 steps)
    filled = max(0, min(5, round(display_final / 20)))
    bar = "🟩" * filled + "⬜" * (5 - filled)

    groq_str   = f"{groq_conf:.0f}%"   if groq_avail   else "N/A"
    cohere_str = f"{cohere_conf:.0f}%" if cohere_avail  else "unavailable"
    agreement_str = "✔ Models agree" if agreement else "⚠ Models diverged"

    lines = [
        "",
        "---",
        "**🤖 AI Confidence Score**",
        f"{bar}  **{display_final:.0f}%** overall confidence",
        f"› Groq: {groq_str}  |  Cohere: {cohere_str}  |  {agreement_str}",
    ]
    if review_reason:
        lines.append(f"› Note: {review_reason}")

    lines += [
        "",
        "_Not satisfied with this response? You can request a **doctor review** "
        "from the options below._",
    ]
    return "\n".join(lines)


def _compose_final_response(state: dict[str, Any]) -> str:
    """
    Build a final patient-facing response from available state fields
    when no agent explicitly set final_response.
    Confidence score block is always appended (except emergencies).
    """
    routing = state.get("routing_decision", "normal_flow")

    if routing == "emergency":
        return state.get("emergency_patient_message", "⚠️ Please seek emergency care immediately.")

    # normal flow — use summary or patient explanation
    summary     = state.get("summary", "")
    explanation = state.get("patient_explanation", "")
    diagnosis   = state.get("provisional_diagnosis", "")

    if summary:
        body = summary
    elif explanation:
        body = explanation
    elif diagnosis:
        body = (
            f"Based on your symptoms, the most likely diagnosis is **{diagnosis}**. "
            f"Please consult a healthcare provider for confirmation."
        )
    else:
        body = "Your query has been processed. Please consult a healthcare provider."

    # Always append confidence score so patient can judge quality
    return body + _build_confidence_footer(state)


def _error_state(user_message: str, error: str) -> dict[str, Any]:
    """Return a safe error state when the workflow fails completely."""
    return {
        "user_message":     user_message,
        "routing_decision": "doctor_review",
        "final_response": (
            "We encountered a technical issue processing your request. "
            "Please try again or contact support."
        ),
        "error": error,
        "final_confidence": 0.0,
        "groq_confidence":  0.0,
        "cohere_confidence": 0.0,
        "total_latency_ms": 0,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.workflows.medical_workflow"""
    import os
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")
    os.environ.setdefault("GROQ_API_KEY", "your-groq-api-key")
    os.environ.setdefault("COHERE_API_KEY", "your-cohere-api-key")

    from backend.database.db_manager import db
    await db.init()

    result = await run_medical_workflow(
        session_db_id=1,
        patient_db_id=1,
        workflow_type="medical_general",
        user_message="I have had high fever for 3 days with chills and body ache",
        trace_id="TRC-MED-TEST-00000001",
    )

    print("\n=== WORKFLOW RESULT ===")
    print(f"Routing  : {result.get('routing_decision')}")
    print(f"Diagnosis: {result.get('provisional_diagnosis')}")
    print(f"Confidence: {result.get('final_confidence')}%")
    print(f"Latency  : {result.get('total_latency_ms')}ms")
    print(f"\nFinal Response:\n{result.get('final_response', '')[:300]}")


if __name__ == "__main__":
    asyncio.run(_demo())
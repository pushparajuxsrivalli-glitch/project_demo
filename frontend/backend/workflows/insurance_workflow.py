"""
MediGraph AI — Insurance Claim Workflow
=========================================
Core LangGraph workflow orchestrating the full insurance claim pipeline.

Architecture
------------
The workflow is a stateful LangGraph graph where every node is a
specialised agent. Conditional edges route execution based on:
  - fraud_risk_level   → high fraud → manual_review branch
  - routing_decision   → auto_approve | manual_review | reject
  - has_document       → with/without supporting documents

Graph topology
--------------
  START
    ↓
  claims_parser_node
    ↓
  [PARALLEL]
  ├── patient_history_node       (retrieve patient claim history)
  └── document_pipeline_node    (OCR + entity extraction if doc attached)
    ↓ [JOIN]
  insurance_policy_retrieval_node  (RAG over ChromaDB policy collection)
    ↓
  claims_validation_node
    ↓
  fraud_detection_node
    ↓
  relevancy_score_node          (Groq + Cohere dual-LLM scoring)
    ↓
  [CONDITIONAL ROUTING]
  ├── high fraud / low relevancy → human_verification_node → logging_node → END
  ├── rejected                  → summarization_node → logging_node → END
  └── approved                  → summarization_node → report_generation_node
                                    → logging_node → END

State
-----
All agents communicate through a shared TypedDict InsuranceGraphState.

LangSmith tracing is enabled automatically when LANGCHAIN_API_KEY is set.

Usage
-----
    from backend.workflows.insurance_workflow import run_insurance_workflow

    result = await run_insurance_workflow(
        session_db_id=5,
        patient_db_id=12,
        claim_description="Hospitalization for dengue fever — 5 days",
        claim_type="Hospitalization",
        amount=45000.0,
        trace_id="TRC-INS-0241-B7E1A2F4",
    )
    print(result["claim_status"])
    print(result["final_response"])
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

log = logging.getLogger("medigraph.insurance_workflow")


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH STATE
# ══════════════════════════════════════════════════════════════════════════════

from typing import TypedDict


class InsuranceGraphState(TypedDict, total=False):
    # ── session / identity ────────────────────────────────────────────────────
    session_id:           str
    session_db_id:        int
    patient_id:           str
    patient_db_id:        int
    claim_id:             str
    claim_db_id:          int
    workflow_type:        str
    trace_id:             Optional[str]
    has_document:         bool
    document_id:          Optional[int]

    # ── raw input ─────────────────────────────────────────────────────────────
    user_message:         str
    claim_description:    str
    claim_type:           str
    amount:               float
    hospital_name:        str

    # ── memory / history outputs ──────────────────────────────────────────────
    patient_memory_block: str
    patient_context:      dict
    history_summary:      str
    past_claims_context:  str
    memory_loaded:        bool

    # ── claims parser outputs ─────────────────────────────────────────────────
    parsed_claim_type:    str
    parsed_amount:        float
    parsed_hospital:      str
    parsed_dates:         dict
    claim_entities:       dict
    claim_parsed:         bool

    # ── document pipeline outputs ─────────────────────────────────────────────
    extracted_text:       str
    extracted_entities:   dict
    doc_type:             str
    ocr_status:           str
    document_done:        bool

    # ── policy retrieval outputs (RAG) ────────────────────────────────────────
    policy_context:       str
    policy_chunks:        list
    matched_clauses:      list
    coverage_confirmed:   bool
    exclusions_found:     list
    policy_retrieved:     bool

    # ── validation outputs ────────────────────────────────────────────────────
    validation_passed:    bool
    validation_errors:    list
    validation_warnings:  list
    coverage_amount:      float
    deductible_applied:   float
    net_payable:          float
    validation_done:      bool

    # ── fraud detection outputs ───────────────────────────────────────────────
    fraud_score:          float      # 0.0 – 1.0
    fraud_risk:           str        # Low | Medium | High | Very High
    fraud_flags:          list[str]
    fraud_reasoning:      str
    fraud_done:           bool

    # ── relevancy scoring outputs (dual LLM) ──────────────────────────────────
    groq_relevancy:       float
    cohere_relevancy:     float
    final_relevancy:      float
    relevancy_delta:      float
    relevancy_agreement:  bool
    relevancy_done:       bool
    relevancy_output:     dict
    relevancy_prompt_block: str

    # ── routing ───────────────────────────────────────────────────────────────
    routing_decision:     str   # auto_approve | manual_review | reject
    rejection_reason:     str

    # ── human verification outputs ────────────────────────────────────────────
    human_review_pending: bool
    reviewer_package:     dict
    review_reason:        str
    review_priority:      str
    approval_id:          Optional[int]
    human_verification_done: bool

    # ── output ────────────────────────────────────────────────────────────────
    claim_status:         str   # approved | rejected | pending_manual | fraud_flagged
    summary:              str
    report_content:       str
    final_response:       str
    summarization_done:   bool
    report_done:          bool
    total_latency_ms:     int


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTING LOGIC HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _insurance_route_selector(state: InsuranceGraphState) -> str:
    """
    Conditional edge selector after relevancy scoring.

    Routing rules (in priority order):
    1. Fraud risk High/Very High  → manual_review
    2. Final relevancy < 50       → reject
    3. Final relevancy < 70       → manual_review
    4. Validation failed          → reject
    5. Otherwise                  → auto_approve
    """
    fraud_risk    = state.get("fraud_risk", "Low")
    final_rel     = state.get("final_relevancy", 0.0)
    val_passed    = state.get("validation_passed", True)
    routing       = state.get("routing_decision", "")

    # honour any explicit routing already set by an agent
    if routing in ("auto_approve", "manual_review", "reject"):
        return routing

    if fraud_risk in ("High", "Very High"):
        return "manual_review"

    if not val_passed:
        return "reject"

    if final_rel < 50.0:
        return "reject"

    if final_rel < 70.0:
        return "manual_review"

    return "auto_approve"


def _post_fraud_route(state: InsuranceGraphState) -> str:
    """
    Route after fraud detection — skip to human review immediately
    if fraud risk is very high, otherwise continue to relevancy scoring.
    """
    fraud_risk = state.get("fraud_risk", "Low")
    if fraud_risk == "Very High":
        log.warning(
            "Very High fraud risk detected — routing to manual review immediately"
        )
        return "manual_review"
    return "relevancy_score"


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def _build_insurance_graph():
    """
    Build and compile the LangGraph StateGraph for the Insurance Claim flow.
    """
    try:
        from langgraph.graph import StateGraph, END  # noqa
    except ImportError:
        log.error("LangGraph not installed. Run: pip install langgraph")
        raise

    from backend.agents.claims_parser_agent        import claims_parser_node
    from backend.agents.patient_history_agent       import patient_history_node
    from backend.agents.insurance_retrieval_agent   import insurance_policy_retrieval_node
    from backend.agents.claims_validation_agent     import claims_validation_node
    from backend.agents.fraud_detection_agent       import fraud_detection_node
    from backend.agents.relevancy_score_agent       import relevancy_score_node
    from backend.agents.human_verification_agent    import human_verification_node
    from backend.agents.summarization_agent         import summarization_node
    from backend.agents.report_generation_agent     import report_generation_node
    from backend.agents.logging_agent               import logging_node
    from backend.workflows.shared_document_pipeline import document_pipeline_node

    graph = StateGraph(InsuranceGraphState)

    # ── register nodes ────────────────────────────────────────────────────────
    graph.add_node("claims_parser",       claims_parser_node)
    graph.add_node("patient_history",     patient_history_node)
    graph.add_node("document_pipeline",   document_pipeline_node)
    graph.add_node("policy_retrieval",    insurance_policy_retrieval_node)
    graph.add_node("claims_validation",   claims_validation_node)
    graph.add_node("fraud_detection",     fraud_detection_node)
    graph.add_node("relevancy_score",     relevancy_score_node)
    graph.add_node("human_verification",  human_verification_node)
    graph.add_node("summarization",       summarization_node)
    graph.add_node("report_generation",   report_generation_node)
    graph.add_node("logging",             logging_node)

    # ── entry ─────────────────────────────────────────────────────────────────
    graph.set_entry_point("claims_parser")

    # ── fan-out: parallel history + document pipeline ─────────────────────────
    graph.add_edge("claims_parser",     "patient_history")
    graph.add_edge("claims_parser",     "document_pipeline")

    # ── fan-in: both complete → policy retrieval ──────────────────────────────
    graph.add_edge("patient_history",   "policy_retrieval")
    graph.add_edge("document_pipeline", "policy_retrieval")

    # ── linear: validation → fraud detection ──────────────────────────────────
    graph.add_edge("policy_retrieval",  "claims_validation")
    graph.add_edge("claims_validation", "fraud_detection")

    # ── conditional after fraud: Very High → skip straight to human review ────
    graph.add_conditional_edges(
        "fraud_detection",
        _post_fraud_route,
        {
            "manual_review":  "human_verification",
            "relevancy_score": "relevancy_score",
        },
    )

    # ── conditional after relevancy scoring ───────────────────────────────────
    graph.add_conditional_edges(
        "relevancy_score",
        _insurance_route_selector,
        {
            "auto_approve":  "summarization",
            "manual_review": "human_verification",
            "reject":        "summarization",
        },
    )

    # ── output pipeline ───────────────────────────────────────────────────────
    graph.add_edge("summarization",      "report_generation")
    graph.add_edge("report_generation",  "logging")

    # ── human review always goes to logging (workflow pauses there) ───────────
    graph.add_edge("human_verification", "logging")

    graph.add_edge("logging", END)

    return graph.compile()


# ── compiled graph singleton (lazy) ──────────────────────────────────────────
_insurance_graph = None


def _get_insurance_graph():
    global _insurance_graph
    if _insurance_graph is None:
        _insurance_graph = _build_insurance_graph()
    return _insurance_graph


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

async def run_insurance_workflow(
    session_db_id:     int,
    patient_db_id:     int,
    claim_description: str,
    claim_type:        str        = "General",
    amount:            float      = 0.0,
    hospital_name:     str        = "",
    document_id:       Optional[int]      = None,
    trace_id:          Optional[str]      = None,
    step_callback:     Optional[Callable] = None,
) -> dict[str, Any]:
    """
    Execute the insurance claim LangGraph workflow.

    Parameters
    ----------
    session_db_id     : integer DB primary key of the ChatSession row
    patient_db_id     : integer DB primary key of the Patient row
    claim_description : free-text description of the claim
    claim_type        : Hospitalization | Pharmacy | Lab Tests | Surgery | …
    amount            : claimed amount in INR
    hospital_name     : hospital / clinic name if applicable
    document_id       : optional uploaded bill / discharge summary ID
    trace_id          : trace ID generated at session start
    step_callback     : optional async callable(agent, stage) for live push

    Returns
    -------
    dict — the final LangGraph state after all nodes have executed.
           Always contains: claim_status, final_response, final_relevancy,
           fraud_risk, routing_decision
    """
    import time
    start = time.monotonic()

    # ── resolve human-readable IDs ────────────────────────────────────────────
    session_id = await _resolve_session_id(session_db_id)
    patient_id = await _resolve_patient_id(patient_db_id)

    log.info(
        "Insurance workflow START | type=%s | amount=%.2f | session=%s | patient=%s",
        claim_type, amount, session_id, patient_id,
    )

    # ── build initial state ───────────────────────────────────────────────────
    initial_state: InsuranceGraphState = {
        "session_id":       session_id,
        "session_db_id":    session_db_id,
        "patient_id":       patient_id,
        "patient_db_id":    patient_db_id,
        "workflow_type":    "insurance_claim",
        "trace_id":         trace_id,
        "user_message":     claim_description,
        "claim_description": claim_description,
        "claim_type":       claim_type,
        "amount":           amount,
        "hospital_name":    hospital_name,
        "has_document":     document_id is not None,
        "document_id":      document_id,
        "routing_decision": "",
    }

    # ── get compiled graph ────────────────────────────────────────────────────
    try:
        graph = _get_insurance_graph()
    except Exception as exc:
        log.error("Failed to build insurance workflow graph: %s", exc)
        return _error_state(claim_description, str(exc))

    # ── execute graph ─────────────────────────────────────────────────────────
    try:
        final_state = await graph.ainvoke(initial_state)
    except Exception as exc:
        log.exception("Insurance workflow execution error: %s", exc)
        return _error_state(claim_description, str(exc))

    # ── attach timing ─────────────────────────────────────────────────────────
    elapsed_ms = int((time.monotonic() - start) * 1000)
    final_state["total_latency_ms"] = elapsed_ms

    # ── ensure final_response is set ─────────────────────────────────────────
    if not final_state.get("final_response"):
        final_state["final_response"] = _compose_final_response(final_state)

    # ── map routing to claim_status ───────────────────────────────────────────
    if not final_state.get("claim_status"):
        routing = final_state.get("routing_decision", "")
        final_state["claim_status"] = {
            "auto_approve":  "approved",
            "manual_review": "pending_manual",
            "reject":        "rejected",
        }.get(routing, "processing")

        # fraud-flagged override
        if final_state.get("fraud_risk") in ("High", "Very High"):
            final_state["claim_status"] = "fraud_flagged"

    log.info(
        "Insurance workflow END | status=%s | relevancy=%.1f | fraud=%s | latency=%dms",
        final_state.get("claim_status", "unknown"),
        final_state.get("final_relevancy", 0.0),
        final_state.get("fraud_risk", "unknown"),
        elapsed_ms,
    )

    return dict(final_state)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

async def _resolve_session_id(session_db_id: int) -> str:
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


def _compose_final_response(state: dict[str, Any]) -> str:
    """Build a patient-facing final message from available state fields."""
    routing   = state.get("routing_decision", "")
    fraud     = state.get("fraud_risk", "Low")
    relevancy = state.get("final_relevancy", 0.0)
    amount    = state.get("net_payable", state.get("amount", 0.0))
    claim_type = state.get("claim_type", "claim")

    if fraud in ("High", "Very High"):
        return (
            f"⚠️ Your {claim_type} claim of ₹{amount:,.2f} has been flagged for "
            f"fraud review. Our team will contact you within 48 hours with further details. "
            f"Claim Reference: {state.get('claim_id', 'N/A')}"
        )

    if routing == "auto_approve":
        return (
            f"✅ Your {claim_type} claim has been approved. "
            f"Net payable amount: ₹{amount:,.2f}. "
            f"You will receive the reimbursement within 5–7 working days. "
            f"Claim Reference: {state.get('claim_id', 'N/A')}"
        )

    if routing == "reject":
        reason = state.get("rejection_reason", "claim does not meet policy criteria")
        return (
            f"❌ Unfortunately, your {claim_type} claim of ₹{amount:,.2f} "
            f"has been rejected. Reason: {reason}. "
            f"You may appeal this decision within 30 days. "
            f"Claim Reference: {state.get('claim_id', 'N/A')}"
        )

    # manual_review / default
    return (
        f"🔍 Your {claim_type} claim of ₹{amount:,.2f} is under manual review. "
        f"A claims officer will assess your case within 2–3 working days. "
        f"Claim Reference: {state.get('claim_id', 'N/A')}"
    )


def _error_state(claim_description: str, error: str) -> dict[str, Any]:
    """Return a safe error state when the workflow fails completely."""
    return {
        "claim_description": claim_description,
        "routing_decision":  "manual_review",
        "claim_status":      "processing",
        "final_response": (
            "We encountered a technical issue processing your claim. "
            "Our team will review it manually within 2–3 working days."
        ),
        "error":             error,
        "final_relevancy":   0.0,
        "groq_relevancy":    0.0,
        "cohere_relevancy":  0.0,
        "fraud_risk":        "Low",
        "fraud_score":       0.0,
        "total_latency_ms":  0,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.workflows.insurance_workflow"""
    import os
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")
    os.environ.setdefault("GROQ_API_KEY", "your-groq-api-key")
    os.environ.setdefault("COHERE_API_KEY", "your-cohere-api-key")

    from backend.database.db_manager import db
    await db.init()

    test_cases = [
        {
            "claim_description": "5-day hospitalization for dengue fever treatment",
            "claim_type": "Hospitalization",
            "amount": 45000.0,
            "hospital_name": "Apollo Hospital",
        },
        {
            "claim_description": "Monthly pharmacy purchase for diabetes medication",
            "claim_type": "Pharmacy",
            "amount": 2500.0,
        },
        {
            "claim_description": "Emergency appendix surgery with overnight stay",
            "claim_type": "Surgery",
            "amount": 120000.0,
            "hospital_name": "Fortis Hospital",
        },
    ]

    for case in test_cases:
        result = await run_insurance_workflow(
            session_db_id=1,
            patient_db_id=1,
            trace_id="TRC-INS-TEST-00000001",
            **case,
        )
        print(f"\n{'='*60}")
        print(f"Claim    : {case['claim_description'][:50]}")
        print(f"Status   : {result.get('claim_status')}")
        print(f"Relevancy: {result.get('final_relevancy', 0):.1f}%")
        print(f"Fraud    : {result.get('fraud_risk')}")
        print(f"Routing  : {result.get('routing_decision')}")
        print(f"Response : {result.get('final_response', '')[:150]}")


if __name__ == "__main__":
    asyncio.run(_demo())

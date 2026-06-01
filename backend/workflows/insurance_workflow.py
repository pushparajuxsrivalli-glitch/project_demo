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
  [PARALLEL]
  ├── document_pipeline_node    (OCR + entity extraction if doc attached)
  └── patient_history_node       (retrieve patient claim history)
    ↓ [JOIN]
  claims_parser_node            (LLM claim extraction — has OCR text in state)
    ↓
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
    1. Explicit routing already set by an agent → honour it
    2. Fraud risk High/Very High  → manual_review
    3. Validation explicitly failed AND relevancy is low → reject
    4. Final relevancy >= 70      → auto_approve
    5. Final relevancy >= 50      → manual_review
    6. Final relevancy < 50 AND validation explicitly failed → reject
    7. Default                    → manual_review  (never auto-reject on missing data)
    """
    fraud_risk    = state.get("fraud_risk", "Low")
    final_rel     = state.get("final_relevancy", 0.0)
    # Only treat validation as failed when explicitly set to False by the agent.
    # Default True so missing policy data alone does not auto-reject.
    val_passed    = state.get("validation_passed", True)
    routing       = state.get("routing_decision", "")

    # honour any explicit routing already set by an agent
    if routing in ("auto_approve", "manual_review", "reject"):
        return routing

    if fraud_risk in ("High", "Very High"):
        return "manual_review"

    if final_rel >= 70.0 and val_passed:
        return "auto_approve"

    if final_rel >= 50.0:
        return "manual_review"

    # Only reject when validation explicitly failed AND relevancy is very low.
    # If relevancy is 0 because no policy chunks were retrieved, send to manual review
    # so a human can assess — not an automatic rejection.
    if not val_passed and final_rel < 50.0 and final_rel > 0.0:
        return "reject"

    # Default: when data is insufficient (relevancy=0, no policy match, etc.)
    # route to manual review rather than silently rejecting.
    return "manual_review"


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

    from backend.agents.claims_parser_agent              import claims_parser_node
    from backend.agents.patient_history_agent             import patient_history_node
    from backend.agents.insurance_retrieval_agent         import insurance_policy_retrieval_node
    from backend.agents.claims_validation_agent           import claims_validation_node
    from backend.agents.fraud_detection_agent             import fraud_detection_node
    from backend.agents.relevancy_score_agent             import relevancy_score_node
    # FIX: use insurance-specific human verification node that reads/writes
    # InsuranceGraphState keys (reviewer_package, review_reason, approval_id …)
    # instead of the medical workflow's doctor_review_package / groq_confidence keys.
    from backend.agents.insurance_human_verification      import human_verification_node
    from backend.agents.summarization_agent               import summarization_node
    from backend.agents.report_generation_agent           import report_generation_node
    from backend.agents.logging_agent                     import logging_node
    from backend.workflows.shared_document_pipeline       import document_pipeline_node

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
    # FIX: document_pipeline and patient_history run in PARALLEL first so
    # extracted_text (OCR output) is in state when claims_parser reads it.
    # Old topology: claims_parser → [document_pipeline ∥ patient_history]
    # New topology: [document_pipeline ∥ patient_history] → claims_parser
    graph.set_entry_point("document_pipeline")

    # ── fan-out: run OCR + history in parallel before parsing ─────────────────
    # Both nodes write to non-overlapping state fields so parallel execution is safe.
    graph.add_edge("document_pipeline", "claims_parser")
    graph.add_edge("patient_history",   "claims_parser")

    # FIX: add a virtual fan-out from START to patient_history
    # LangGraph requires explicit START edge for each parallel entry node.
    from langgraph.graph import START  # noqa: F401 — imported inside function scope
    graph.add_edge(START, "patient_history")

    # ── claims_parser → policy retrieval (linear) ─────────────────────────────
    graph.add_edge("claims_parser",     "policy_retrieval")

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

    # ── intent detection: eligibility query vs actual claim submission ──────
    eligibility_result = await _handle_eligibility_query_if_needed(
        claim_description=claim_description,
        claim_type=claim_type,
        amount=amount,
        session_id=session_id,
    )
    if eligibility_result is not None:
        log.info("Eligibility query detected — short-circuit before graph")
        elapsed_ms = int((time.monotonic() - start) * 1000)
        eligibility_result["total_latency_ms"] = elapsed_ms
        return eligibility_result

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
#  INTENT DETECTION — eligibility query short-circuit
# ══════════════════════════════════════════════════════════════════════════════

# Keywords that signal the user is asking about coverage/eligibility,
# NOT submitting an actual claim.
_ELIGIBILITY_KEYWORDS = [
    "will my plan cover", "does my plan cover", "is it covered",
    "will insurance cover", "will it be covered", "am i covered",
    "covered under", "does my policy cover", "cover this",
    "eligible for", "can i claim", "is dental covered",
    "is this covered", "cover dental", "does it cover",
    "will this be covered", "get reimbursed", "will i get reimbursed",
    "do i need pre-authorization", "pre auth", "waiting period",
    "does my insurance", "will my insurance",
    # general coverage questions
    "what does my", "what is covered", "what's covered",
    "what are the benefits", "what does insurance cover",
    "is there coverage", "coverage for", "cover for",
    "how much will", "how much does", "how much is covered",
    "what procedures", "which treatments", "tell me about coverage",
    "explain my coverage", "explain coverage", "about my policy",
    "about my plan", "policy cover", "plan cover",
    "can you tell me", "can you explain",
    # document / process questions — asking HOW to claim, not submitting one
    "what documents", "which documents", "documents required",
    "documents do i need", "documents needed", "what do i need to",
    "how do i", "how to", "how can i", "steps to", "process for",
    "procedure for", "what is the process", "how does it work",
    "what are the requirements", "requirements for",
    "documents that i", "documents to raise", "documents for claim",
    "raise a claim", "file a claim", "submit a claim",  # when asked as a question
]

_CLAIM_KEYWORDS = [
    "i was hospitalized", "i had surgery", "i am claiming",
    "i am submitting", "please process", "please reimburse",
    "i underwent", "my treatment cost", "i need to file",
    "i have a bill", "my bill", "attached bill", "uploaded bill",
    "i was discharged", "discharged from",
    "i am filing", "filing my claim",
    "claim submission",
]


def _classify_intent(text: str) -> str:
    """
    Classify user message intent.

    Returns
    -------
    "eligibility"  — user is asking whether something is covered / how to claim
    "claim"        — user is actively submitting a claim with a real amount/bill
    """
    lower = text.lower().strip()

    # Step 1: question-pattern check runs FIRST — "what documents to raise a claim"
    # is a question even if it contains the word "claim"
    import re
    has_amount = bool(re.search(r"(?:₹|rs\.?\s*|inr\s*)[\d,]+", lower))
    question_words = ["will", "can", "does", "do", "is", "are", "should", "would",
                      "what", "which", "how", "when", "where", "why", "tell", "explain"]
    looks_like_question = (
        any(lower.startswith(w) for w in question_words)
        or "?" in lower
    )

    # If it looks like a question AND has no monetary amount → eligibility, always
    if looks_like_question and not has_amount:
        return "eligibility"

    # Step 2: no amount at all → treat as question regardless of keywords
    if not has_amount:
        return "eligibility"

    # Step 3: only check claim keywords when there IS an amount (real submission signals)
    if any(kw in lower for kw in _CLAIM_KEYWORDS):
        return "claim"

    # Step 4: check eligibility keywords
    if any(kw in lower for kw in _ELIGIBILITY_KEYWORDS):
        return "eligibility"

    return "claim"


async def _handle_eligibility_query_if_needed(
    claim_description: str,
    claim_type: str,
    amount: float,
    session_id: str,
) -> "dict[str, Any] | None":
    """
    If the user's message is an eligibility/coverage question (not a real claim),
    do a targeted RAG lookup and return a helpful structured answer immediately,
    bypassing the full LangGraph pipeline.

    Returns None if the message is an actual claim submission (caller should proceed normally).
    """
    intent = _classify_intent(claim_description)
    if intent != "eligibility":
        return None

    log.info("Eligibility intent detected for: %s", claim_description[:80])

    # ── infer procedure/claim type from description ────────────────────────────
    lower = claim_description.lower()
    inferred_type = claim_type or "General"
    if any(kw in lower for kw in ["dental", "tooth", "teeth", "orthodon", "root canal", "filling", "extraction"]):
        inferred_type = "Dental"
    elif any(kw in lower for kw in ["vision", "glasses", "spectacles", "eye", "cataract", "lasik"]):
        inferred_type = "Vision"
    elif any(kw in lower for kw in ["maternity", "delivery", "pregnancy", "prenatal"]):
        inferred_type = "Maternity"
    elif any(kw in lower for kw in ["physiotherapy", "rehab", "rehabilitation"]):
        inferred_type = "Physiotherapy"
    elif any(kw in lower for kw in ["surgery", "surgical", "operation"]):
        inferred_type = "Surgery"
    elif any(kw in lower for kw in ["hospital", "hospitalization", "admission", "inpatient"]):
        inferred_type = "Hospitalization"
    elif any(kw in lower for kw in ["pharmacy", "medicine", "drug", "tablet", "prescription"]):
        inferred_type = "Pharmacy"
    elif any(kw in lower for kw in ["lab", "test", "blood", "scan", "mri", "ct", "x-ray", "diagnostic"]):
        inferred_type = "Lab Tests"

    # ── retrieve coverage and exclusion clauses via RAG ────────────────────────
    try:
        from backend.rag.insurance_rag import insurance_rag as _rag
        from backend.utils.llm_clients import groq_chat_completion as groq_completion

        coverage_result = await _rag.retrieve_coverage_clauses(
            claim_type=inferred_type,
            description=claim_description,
            n_results=4,
        )
        exclusion_result = await _rag.retrieve_exclusions(
            claim_type=inferred_type,
            description=claim_description,
            n_results=3,
        )

        coverage_chunks = [c.content for c in coverage_result.chunks] if coverage_result.chunks else []
        exclusion_chunks = [c.content for c in exclusion_result.chunks] if exclusion_result.chunks else []

        # ── ask LLM to interpret the policy context for this question ──────────
        policy_context = "\n\n".join(coverage_chunks) if coverage_chunks else "No specific coverage clauses found."
        exclusion_context = "\n\n".join(exclusion_chunks) if exclusion_chunks else "No specific exclusion clauses found."

        amount_note = f" (estimated cost: ₹{amount:,.0f})" if amount else ""

        llm_prompt = (
            f"A patient is asking an insurance eligibility question:\n"
            f"  \"{claim_description}\"\n\n"
            f"Procedure type: {inferred_type}{amount_note}\n\n"
            f"COVERAGE CLAUSES FROM POLICY:\n{policy_context}\n\n"
            f"EXCLUSION CLAUSES FROM POLICY:\n{exclusion_context}\n\n"
            f"Write a clear, friendly, 3-4 sentence response explaining:\n"
            f"1. Whether this type of procedure is typically covered\n"
            f"2. Any important conditions, waiting periods, or sub-limits that apply\n"
            f"3. What the patient should do next (pre-authorization, how to file a claim, etc.)\n"
            f"Be honest if the policy context is unclear. Do NOT make up coverage details."
        )

        llm_answer = await groq_completion(
            system_prompt="You are a helpful insurance advisor for MediGraph AI. Answer coverage questions clearly and honestly based only on the policy context provided.",
            user_prompt=llm_prompt,
            temperature=0.3,
            max_tokens=400,
        )

    except Exception as exc:
        log.warning("Eligibility RAG/LLM failed: %s — using fallback", exc)
        llm_answer = (
            f"Based on standard health insurance policies, {inferred_type.lower()} procedures "
            f"may or may not be covered depending on your specific plan. "
            f"Please review your policy document or contact our support team with your policy number "
            f"to get a definitive answer."
        )
        coverage_chunks = []
        exclusion_chunks = []

    # ── assemble structured eligibility response ───────────────────────────────
    amount_line = f"  Estimated Cost  : ₹{amount:,.0f}\n" if amount else ""
    coverage_note = ""
    if coverage_chunks:
        coverage_note = "\nWhat Your Policy Says\n" + "\n".join(f"  • {c[:120]}..." for c in coverage_chunks[:2]) + "\n"
    exclusion_note = ""
    if exclusion_chunks:
        exclusion_note = "\nPotential Exclusions to Check\n" + "\n".join(f"  • {c[:120]}..." for c in exclusion_chunks[:2]) + "\n"

    response = (
        f"Coverage Eligibility Check\n\n"
        f"💡 {llm_answer.strip()}\n"
        f"{coverage_note}"
        f"{exclusion_note}"
        f"\nYour Query Details\n"
        f"  Procedure Type  : {inferred_type}\n"
        f"{amount_line}"
        f"\nNext Steps\n"
        f"  1. If you decide to proceed, start a formal claim from the Insurance section.\n"
        f"  2. Collect your bill, discharge summary, and doctor's prescription.\n"
        f"  3. Submit the claim within 30 days of the procedure.\n"
        f"  4. For pre-authorization requirements, call our helpline before the procedure.\n\n"
        f"This is a general eligibility check — actual claim decisions depend on your policy details and submitted documents."
    )

    return {
        "workflow_type":      "insurance_claim",
        "claim_status":       "eligibility_check",
        "routing_decision":   "eligibility_query",
        "final_response":     response,
        "patient_summary":    response,
        "summary":            f"Eligibility query | type={inferred_type} | amount={amount:.0f}",
        "fraud_risk":         "Low",
        "fraud_score":        0.0,
        "final_relevancy":    0.0,
        "groq_relevancy":     0.0,
        "cohere_relevancy":   0.0,
        "summarization_done": True,
        "session_id":         session_id,
    }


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
    # Prefer net_payable (post-deductible), then API-supplied amount,
    # then parsed_amount (extracted by claims_parser), then parsed_claim total
    parsed_claim = state.get("parsed_claim") or {}
    amount = float(
        state.get("net_payable")
        or state.get("amount")
        or state.get("parsed_amount")
        or parsed_claim.get("total_amount_claimed")
        or 0.0
    )
    claim_type = state.get("claim_type") or parsed_claim.get("claim_type") or "claim"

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

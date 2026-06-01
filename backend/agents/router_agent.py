"""
MediGraph AI — Router Agent
=============================
The first node in every LangGraph workflow.

Responsibilities
----------------
- Classify incoming user input as one of:
    * medical_general   — symptom chat, health questions
    * medical_prescription — prescription-related query (may include upload)
    * medical_report    — lab / scan report diagnosis (may include upload)
    * insurance_claim   — insurance submission or query
    * emergency         — immediate life-threatening signals detected
    * out_of_scope      — non-medical, non-insurance input

- Detect emergency signals early (before full workflow) so the Emergency
  Agent can be invoked immediately without going through the full diagnosis
  pipeline.

- Return a structured RouterDecision that downstream LangGraph conditional
  edges use to select the correct subgraph.

Design
------
- Uses Groq (fast, low-latency) as the primary classification LLM.
- Falls back to keyword heuristics if the LLM call fails, so the workflow
  never silently breaks.
- Stateless: no session or patient context required at routing time.
  Patient context is injected later by the Memory Agent.

LangGraph integration
---------------------
The router node receives the GraphState and writes:
    state["routing_decision"]
    state["workflow_type"]
    state["emergency_detected"]

Downstream conditional edges read state["routing_decision"] to branch.

Usage (standalone)
------------------
    from backend.agents.router_agent import RouterAgent

    agent = RouterAgent()
    decision = await agent.route(
        user_input="I have severe chest pain and can't breathe",
        has_document=False,
    )
    print(decision.workflow_type)    # "emergency"
    print(decision.emergency_detected)  # True

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.router_agent import router_node

    # in your graph definition:
    graph.add_node("router", router_node)
    graph.add_conditional_edges("router", route_selector)
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.router_agent")

# ── Emergency keyword lists ───────────────────────────────────────────────────
# Used as a fast pre-check BEFORE calling the LLM to catch critical cases
# even if the LLM call is slow or fails.

EMERGENCY_KEYWORDS: list[str] = [
    # cardiac
    "chest pain", "heart attack", "cardiac arrest", "palpitation",
    "crushing chest", "left arm pain", "jaw pain radiating",
    # respiratory
    "can't breathe", "cannot breathe", "difficulty breathing",
    "shortness of breath", "choking", "airway", "asphyxia",
    # neurological
    "stroke", "face drooping", "arm weakness", "speech difficulty",
    "sudden severe headache", "loss of consciousness", "unconscious",
    "seizure", "convulsion", "paralysis",
    # trauma / bleeding
    "severe bleeding", "uncontrolled bleeding", "deep wound",
    "fracture", "broken bone",
    # allergic
    "anaphylaxis", "throat swelling", "tongue swelling",
    "severe allergic",
    # other critical
    "overdose", "poisoning", "suicide", "suicidal",
    "not breathing", "no pulse", "passed out", "fainted",
    "severe burn",
]

INSURANCE_KEYWORDS: list[str] = [
    "claim", "insurance", "policy", "reimburse", "reimbursement",
    "cashless", "pre-authorization", "tpa", "hospital bill",
    "coverage", "premium", "insured", "beneficiary",
    "discharge summary", "submit claim", "claim form",
    "mediclaim", "health cover",
]

PRESCRIPTION_KEYWORDS: list[str] = [
    "prescription", "medicine", "medication", "tablet", "capsule",
    "dosage", "dose", "drug", "pharmacy", "refill",
    "prescribed", "doctor wrote", "explain this medicine",
    "can i take", "side effect", "interaction",
]

REPORT_KEYWORDS: list[str] = [
    "report", "blood test", "lab report", "scan", "x-ray", "xray",
    "mri", "ct scan", "ultrasound", "ecg", "eeg",
    "biopsy", "test result", "result shows", "pathology",
    "hemoglobin", "platelet", "wbc", "rbc", "creatinine",
    "glucose level", "hba1c", "thyroid",
]


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RouterDecision:
    """
    The output of the Router Agent.

    Fields
    ------
    workflow_type : str
        One of: medical_general | medical_prescription | medical_report |
                insurance_claim | emergency | out_of_scope
    routing_decision : str
        Same as workflow_type but used by LangGraph conditional edges.
    emergency_detected : bool
        True when life-threatening signals are found.
    confidence : float
        Router's confidence in its classification (0.0–1.0).
    reason : str
        Short explanation of why this route was chosen.
    llm_used : bool
        Whether the LLM was used (False = keyword fallback).
    raw_classification : str
        Raw text returned by the LLM before parsing.
    """
    workflow_type: str = "medical_general"
    routing_decision: str = "medical_general"
    emergency_detected: bool = False
    confidence: float = 0.9
    reason: str = ""
    llm_used: bool = False
    raw_classification: str = ""

    def is_medical(self) -> bool:
        return self.workflow_type.startswith("medical")

    def is_insurance(self) -> bool:
        return self.workflow_type == "insurance_claim"

    def is_emergency(self) -> bool:
        return self.emergency_detected or self.workflow_type == "emergency"

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_type": self.workflow_type,
            "routing_decision": self.routing_decision,
            "emergency_detected": self.emergency_detected,
            "confidence": self.confidence,
            "reason": self.reason,
            "llm_used": self.llm_used,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTER AGENT
# ══════════════════════════════════════════════════════════════════════════════

class RouterAgent:
    """
    Classifies user input and selects the appropriate workflow.

    Two-stage classification:
    1. Fast keyword pre-check (emergency + obvious categories)
    2. LLM-based classification for ambiguous cases

    The LLM stage uses a structured prompt that forces a JSON response
    so we can parse it reliably without regex hacks.
    """

    # Classification categories returned by the LLM
    VALID_TYPES = {
        "medical_general",
        "medical_prescription",
        "medical_report",
        "insurance_claim",
        "emergency",
        "out_of_scope",
    }

    def __init__(self) -> None:
        self._groq_client = None
        self._model = os.getenv("GROQ_ROUTER_MODEL", "llama3-8b-8192")

    # ── Groq client (lazy init) ───────────────────────────────────────────────

    def _get_groq(self):
        if self._groq_client is None:
            try:
                from groq import Groq  # noqa: PLC0415
                self._groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception as exc:
                log.warning("Could not initialise Groq client: %s", exc)
        return self._groq_client

    # ══════════════════════════════════════════════════════════════════════════
    #  PUBLIC API
    # ══════════════════════════════════════════════════════════════════════════

    async def route(
        self,
        user_input: str,
        has_document: bool = False,
        workflow_hint: Optional[str] = None,
        doc_type: str = "",
    ) -> RouterDecision:
        """
        Classify the user input and return a RouterDecision.

        Parameters
        ----------
        user_input    : The raw message from the user.
        has_document  : True if the user attached a file.
        workflow_hint : Optional hint from the session (e.g. if the session
                        was started as 'medical_prescription', honour that).

        Returns
        -------
        RouterDecision with workflow_type and emergency_detected set.
        """
        text = user_input.strip().lower()

        # ── Stage 0: Greeting / non-clinical short-circuit ───────────────────
        # Pure greetings and meta-questions should never enter the medical pipeline.
        _GREETING_EXACT = {
            "hi", "hello", "hey", "hii", "helo", "heyy",
            "good morning", "good afternoon", "good evening",
            "what can you help me with", "what can you do",
            "who are you", "help", "hi there", "hello there",
            "what do you do", "what is this", "how does this work",
        }
        _GREETING_STARTS = (
            "hi ", "hello ", "hey ", "what can you",
            "who are you", "what are you",
        )
        if (
            text in _GREETING_EXACT
            or any(text.startswith(p) for p in _GREETING_STARTS)
            or len(text.split()) <= 2 and not any(
                med in text for med in ["pain", "ache", "fever", "cough", "sick", "ill",
                                        "hurt", "bleed", "nausea", "dizzy", "rash", "swelling"]
            )
        ):
            log.info("Non-clinical input detected — routing to out_of_scope")
            return RouterDecision(
                workflow_type="out_of_scope",
                routing_decision="out_of_scope",
                confidence=0.99,
                reason="Greeting or non-clinical input — no medical workflow needed.",
                llm_used=False,
            )

        # ── Stage 1: Emergency pre-check (always first) ──────────────────────
        if self._is_emergency(text):
            log.info("Emergency detected by keyword pre-check")
            return RouterDecision(
                workflow_type="emergency",
                routing_decision="emergency",
                emergency_detected=True,
                confidence=0.98,
                reason="Emergency keywords detected in user input.",
                llm_used=False,
            )

        # ── Stage 2: Honour session workflow hint ────────────────────────────
        if workflow_hint and workflow_hint in self.VALID_TYPES:
            decision = self._apply_document_hint(workflow_hint, has_document, doc_type)
            log.info("Routing via session hint: %s", decision.workflow_type)
            return decision

        # ── Stage 3: Keyword heuristics for clear-cut cases ──────────────────
        keyword_decision = self._keyword_classify(text, has_document)
        if keyword_decision and keyword_decision.confidence >= 0.85:
            log.info(
                "Routing via keyword heuristic: %s (conf=%.2f)",
                keyword_decision.workflow_type,
                keyword_decision.confidence,
            )
            return keyword_decision

        # ── Stage 4: LLM classification for ambiguous cases ──────────────────
        try:
            llm_decision = await self._llm_classify(user_input, has_document)
            if llm_decision:
                log.info(
                    "Routing via LLM: %s (conf=%.2f)",
                    llm_decision.workflow_type,
                    llm_decision.confidence,
                )
                return llm_decision
        except Exception as exc:
            log.warning("LLM classification failed, falling back to heuristic: %s", exc)

        # ── Stage 5: Final fallback — return keyword result or default ────────
        return keyword_decision or RouterDecision(
            workflow_type="medical_general",
            routing_decision="medical_general",
            confidence=0.5,
            reason="No clear classification found; defaulting to medical_general.",
            llm_used=False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  STAGE 1 — EMERGENCY DETECTION
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _is_emergency(text: str) -> bool:
        """Return True if the text contains any emergency keyword."""
        return any(kw in text for kw in EMERGENCY_KEYWORDS)

    # ══════════════════════════════════════════════════════════════════════════
    #  STAGE 2 — DOCUMENT / WORKFLOW HINT
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _apply_document_hint(
        hint: str,
        has_document: bool,
        doc_type: str = "",
    ) -> RouterDecision:
        """
        If the session already has a workflow type set, respect it.
        Upgrade prescription/report hints when a document is attached,
        using the doc_type already classified by the upload pipeline.
        """
        workflow = hint

        if has_document:
            # If the upload pipeline already classified the document, use that.
            if doc_type in ("prescription", "discharge_summary", "medication_list"):
                workflow = "medical_prescription"
            elif doc_type in ("report", "lab_report", "scan", "imaging", "pathology"):
                workflow = "medical_report"
            elif hint == "medical_general":
                # No doc_type yet — default to prescription (most common for uploads)
                workflow = "medical_prescription"
            # Never downgrade an explicit prescription/report hint
            elif hint in ("medical_prescription", "medical_report"):
                workflow = hint

        return RouterDecision(
            workflow_type=workflow,
            routing_decision=workflow,
            confidence=0.95,
            reason=f"Session workflow hint: {hint} | doc_type: {doc_type or 'unknown'}",
            llm_used=False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  STAGE 3 — KEYWORD HEURISTICS
    # ══════════════════════════════════════════════════════════════════════════

    def _keyword_classify(
        self, text: str, has_document: bool
    ) -> Optional[RouterDecision]:
        """
        Score the text against keyword lists.
        Returns None if no category scores above threshold.
        """
        scores: dict[str, int] = {
            "insurance_claim": 0,
            "medical_prescription": 0,
            "medical_report": 0,
            "medical_general": 0,
        }

        for kw in INSURANCE_KEYWORDS:
            if kw in text:
                scores["insurance_claim"] += 2

        for kw in PRESCRIPTION_KEYWORDS:
            if kw in text:
                scores["medical_prescription"] += 1

        for kw in REPORT_KEYWORDS:
            if kw in text:
                scores["medical_report"] += 1

        # general medical fallback keywords
        general_kw = [
            "pain", "fever", "cough", "cold", "headache", "nausea",
            "vomiting", "dizziness", "tired", "fatigue", "rash",
            "swelling", "infection", "doctor", "hospital", "symptom",
            "feeling", "hurt", "ache", "sick", "ill",
        ]
        for kw in general_kw:
            if kw in text:
                scores["medical_general"] += 1

        # document attachment boosts prescription / report score
        if has_document:
            scores["medical_prescription"] += 2
            scores["medical_report"] += 2

        best = max(scores, key=lambda k: scores[k])
        best_score = scores[best]

        if best_score == 0:
            return None

        # map score to rough confidence
        confidence = min(0.5 + best_score * 0.1, 0.92)

        # if scores are very close between prescription and report, prefer
        # report when a document is attached and the query is not prescription-specific
        if (
            has_document
            and abs(scores["medical_report"] - scores["medical_prescription"]) <= 1
            and scores["insurance_claim"] == 0
        ):
            best = "medical_report"

        return RouterDecision(
            workflow_type=best,
            routing_decision=best,
            confidence=confidence,
            reason=f"Keyword match score: {best_score} for '{best}'",
            llm_used=False,
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  STAGE 4 — LLM CLASSIFICATION
    # ══════════════════════════════════════════════════════════════════════════

    _SYSTEM_PROMPT = """You are a medical triage routing assistant.

Classify the user's message into EXACTLY ONE of these categories:

1. medical_general     - symptom questions, health queries, general medical advice
2. medical_prescription - questions about medicines, prescriptions, dosages, drug info
3. medical_report      - questions about lab reports, blood tests, scans, imaging results
4. insurance_claim     - insurance claims, policy queries, reimbursement requests
5. emergency           - life-threatening symptoms (chest pain, stroke, no breathing, overdose)
6. out_of_scope        - completely unrelated to healthcare or insurance

Rules:
- Respond ONLY with a valid JSON object. No markdown, no explanation outside JSON.
- If the user mentions uploading a document with report keywords → medical_report
- If the user mentions uploading a document with prescription keywords → medical_prescription
- Emergency takes highest priority — check for life-threatening signals first.

Required JSON format:
{
  "workflow_type": "<one of the 6 categories>",
  "confidence": <float 0.0 to 1.0>,
  "reason": "<one sentence explanation>",
  "emergency_detected": <true or false>
}"""

    async def _llm_classify(
        self, user_input: str, has_document: bool
    ) -> Optional[RouterDecision]:
        """
        Use Groq LLM to classify the input.
        Returns None if the LLM response cannot be parsed.
        """
        import asyncio
        import json

        groq = self._get_groq()
        if not groq:
            return None

        doc_note = " (Note: the user has also attached a document.)" if has_document else ""
        user_msg = f"{user_input}{doc_note}"

        def _call() -> str:
            response = groq.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=200,
            )
            return response.choices[0].message.content.strip()

        raw = await asyncio.to_thread(_call)

        # strip markdown fences if present
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            log.warning("Could not parse LLM router response as JSON: %s", raw[:200])
            return None

        workflow_type = parsed.get("workflow_type", "").strip()
        if workflow_type not in self.VALID_TYPES:
            log.warning("LLM returned unknown workflow_type: %s", workflow_type)
            workflow_type = "medical_general"

        return RouterDecision(
            workflow_type=workflow_type,
            routing_decision=workflow_type,
            emergency_detected=bool(parsed.get("emergency_detected", False)),
            confidence=float(parsed.get("confidence", 0.8)),
            reason=parsed.get("reason", ""),
            llm_used=True,
            raw_classification=raw,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

# Module-level singleton so the Groq client is only created once
_router_agent = RouterAgent()


async def router_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Router Agent.

    Reads from state:
        state["user_message"]    : str — the latest user message
        state["has_document"]    : bool — whether a document is attached
        state["workflow_type"]   : str | None — hint from session creation

    Writes to state:
        state["routing_decision"]   : str
        state["workflow_type"]      : str (may override the hint)
        state["emergency_detected"] : bool
        state["router_confidence"]  : float
        state["router_reason"]      : str
    """
    user_message: str = state.get("user_message", "")
    has_document: bool = state.get("has_document", False)
    workflow_hint: Optional[str] = state.get("workflow_type")

    decision = await _router_agent.route(
        user_input=user_message,
        has_document=has_document,
        workflow_hint=workflow_hint,
        doc_type=state.get("doc_type", ""),
    )

    log.info(
        "Router decision: %s | emergency=%s | confidence=%.2f",
        decision.workflow_type,
        decision.emergency_detected,
        decision.confidence,
    )

    return {
        **state,
        "routing_decision": decision.routing_decision,
        "workflow_type": decision.workflow_type,
        "emergency_detected": decision.emergency_detected,
        "router_confidence": decision.confidence,
        "router_reason": decision.reason,
    }


def route_selector(state: dict[str, Any]) -> str:
    """
    LangGraph conditional edge selector.
    Returns the name of the next node based on routing_decision.

    Register this as the condition function in:
        graph.add_conditional_edges("router", route_selector, {...})

    Expected node name mapping (caller must pass a matching dict):
        {
            "emergency":              "emergency_node",
            "medical_general":        "conversation_memory_node",
            "medical_prescription":   "conversation_memory_node",
            "medical_report":         "conversation_memory_node",
            "insurance_claim":        "claims_parser_node",
            "out_of_scope":           "out_of_scope_node",
        }
    """
    return state.get("routing_decision", "medical_general")


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.router_agent"""
    agent = RouterAgent()

    test_cases = [
        ("I have severe chest pain and my left arm is numb", False),
        ("Can you explain what metformin 500mg is used for?", False),
        ("I uploaded my blood test report, what does it say?", True),
        ("I want to submit an insurance claim for my hospitalization", False),
        ("I've had a mild headache since yesterday", False),
        ("What's the weather today?", False),
    ]

    for msg, has_doc in test_cases:
        decision = await agent.route(msg, has_document=has_doc)
        print(
            f"\nInput : {msg[:60]}"
            f"\nRoute : {decision.workflow_type}"
            f"\nEmerg : {decision.emergency_detected}"
            f"\nConf  : {decision.confidence:.2f}"
            f"\nReason: {decision.reason}"
            f"\nLLM   : {decision.llm_used}"
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

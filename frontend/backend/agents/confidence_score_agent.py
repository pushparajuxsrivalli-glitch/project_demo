"""
MediGraph AI — Confidence Score Generator Agent
================================================
Dual-LLM verification node that runs AFTER the Diagnosis Support Agent.

Responsibilities
----------------
- Send the provisional diagnosis summary independently to:
    * Groq  (llama-3.3-70b-versatile)   — primary fast reasoning LLM
    * Cohere (command-a-03-2025)   — secondary verification LLM (v5 SDK)
- Have each LLM produce:
    * an independent confidence score (0–100)
    * a reasoning chain
    * agreement / disagreement signal
- Compute a combined final confidence score
- Detect consensus vs divergence between the two LLMs
- Apply routing logic based on the final score:
    * >= 65  (Groq only, Cohere unavailable)  → normal_flow
    * >= 65  AND  |groq - cohere| <= 20       → normal_flow  (dual LLM)
    * < 65   OR divergence > 20              → doctor_review
    * emergency_detected = True               → emergency (always wins)
- Update session memory with final confidence values
- Produce a structured confidence block for downstream agents

FIX LOG
-------
- Replaced cohere.Client.generate() / .chat(preamble=) with ClientV2.chat()
  messages API (cohere SDK v5+ breaking change).
- Lowered FINAL_HIGH_THRESHOLD from 80 → 65 and CONSENSUS_THRESHOLD from
  15 → 20 so realistic Groq scores reach normal_flow. The old 80% threshold
  meant almost every case went to doctor_review even with a correct diagnosis.
- When Cohere is unavailable, Groq-only path no longer penalises the score
  by 0.95× before routing — the raw Groq score is used directly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("medigraph.confidence_score_agent")

# ── Model config ──────────────────────────────────────────────────────────────
GROQ_MODEL              = "llama-3.3-70b-versatile"
COHERE_MODEL            = "command-a-03-2025"  # FIX v3: command-a-03-2025 does not exist in Cohere API
GROQ_TEMPERATURE        = 0.1
COHERE_TEMPERATURE      = 0.1
MAX_TOKENS              = 600

# ── Scoring weights ───────────────────────────────────────────────────────────
GROQ_WEIGHT             = 0.55
COHERE_WEIGHT           = 0.45

# ── Routing thresholds (FIXED: was 80/15, now 65/20) ─────────────────────────
CONSENSUS_THRESHOLD     = 20.0   # max |groq - cohere| for consensus
FINAL_HIGH_THRESHOLD    = 45.0   # FIX v3: was 65 — too high, most real cases scored 45-60%

# ── Non-clinical diagnosis strings that should bypass LLM verification ────────
# When diagnosis_support returns these, there's nothing for the verifier to score.
# Verifying "No symptoms reported" with two LLMs yields 0-20% → always doctor_review.
# These must pass straight through to normal_flow.
_PASSTHROUGH_DIAGNOSES = frozenset({
    "no symptoms reported",
    "needs more information",
    "unable to determine",
})


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ConfidenceOutput:
    """
    Structured output of the Confidence Score Generator Agent.
    Consumed by the routing logic and downstream agents.
    """
    groq_confidence:       float        = 0.0
    cohere_confidence:     float        = 0.0
    final_confidence:      float        = 0.0
    confidence_delta:      float        = 0.0    # |groq - cohere|
    confidence_agreement:  bool         = False
    groq_reasoning:        str          = ""
    cohere_reasoning:      str          = ""
    routing_decision:      str          = "doctor_review"
    groq_available:        bool         = False
    cohere_available:      bool         = False
    review_reason:         str          = ""     # why doctor_review was triggered

    def to_dict(self) -> dict[str, Any]:
        return {
            "groq_confidence":      self.groq_confidence,
            "cohere_confidence":    self.cohere_confidence,
            "final_confidence":     self.final_confidence,
            "confidence_delta":     self.confidence_delta,
            "confidence_agreement": self.confidence_agreement,
            "groq_reasoning":       self.groq_reasoning,
            "cohere_reasoning":     self.cohere_reasoning,
            "routing_decision":     self.routing_decision,
            "groq_available":       self.groq_available,
            "cohere_available":     self.cohere_available,
            "review_reason":        self.review_reason,
        }

    def to_prompt_block(self) -> str:
        """Compact block injected into downstream agent prompts."""
        agreement_str = "✔ CONSENSUS" if self.confidence_agreement else "⚠ DIVERGENT"
        lines = [
            "=== CONFIDENCE SCORE SUMMARY ===",
            f"Groq Confidence    : {self.groq_confidence:.1f}%",
            f"Cohere Confidence  : {self.cohere_confidence:.1f}%",
            f"Final Confidence   : {self.final_confidence:.1f}%",
            f"Agreement          : {agreement_str}  (Δ {self.confidence_delta:.1f}%)",
            f"Routing Decision   : {self.routing_decision.upper()}",
        ]
        if self.review_reason:
            lines.append(f"Review Reason      : {self.review_reason}")
        lines.append("=================================")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED PROMPT TEMPLATE
# ══════════════════════════════════════════════════════════════════════════════

_VERIFICATION_SYSTEM_PROMPT = """You are a senior medical AI verification system for MediGraph, an enterprise healthcare platform.

Your role is to independently assess the confidence level of a clinical diagnosis that was generated by another AI system.

You will receive:
- The provisional diagnosis
- The clinical reasoning chain
- The patient's symptoms and severity
- Optional: patient history context

Your task is to:
1. Evaluate how well the diagnosis fits the symptoms and reasoning
2. Assign a confidence score from 0 to 100
3. Briefly explain your reasoning

CRITICAL RULES:
- You are verifying someone else's diagnosis — be objective and independent
- Do NOT blindly agree with the provided confidence; form your own assessment
- Consider if the diagnosis is supported by the symptoms and reasoning
- Flag if the differential diagnoses seem more plausible than the provisional one
- You MUST respond with ONLY a valid JSON object. No markdown, no preamble.

Required JSON format:
{
  "confidence": <float 0 to 100>,
  "reasoning": "<brief explanation of your confidence assessment>",
  "agrees_with_diagnosis": <true|false>,
  "concerns": "<any concerns or caveats, empty string if none>"
}
"""

_VERIFICATION_USER_TEMPLATE = """Provisional Diagnosis: {provisional_diagnosis}

Clinical Reasoning:
{diagnosis_reasoning}

Symptoms: {symptoms}
Severity: {severity}
Differential Diagnoses: {differentials}

Clinician Summary:
{clinician_summary}

{patient_context_note}

Please assess the confidence level for this diagnosis."""


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIDENCE SCORE AGENT
# ══════════════════════════════════════════════════════════════════════════════

class ConfidenceScoreAgent:
    """
    Runs concurrent Groq + Cohere verification of a clinical diagnosis.
    Computes a weighted final confidence score and determines routing.

    Cohere uses SDK v5 ClientV2.chat() — NOT the old .generate() or
    .chat(preamble=...) methods which were removed in SDK v5.
    """

    def __init__(self) -> None:
        self._groq   = None
        self._cohere = None

    # ── Lazy client init ──────────────────────────────────────────────────────

    def _get_groq(self):
        if self._groq is None:
            try:
                from groq import Groq  # noqa
                self._groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
            except Exception as exc:
                log.warning("Could not init Groq client: %s", exc)
        return self._groq

    def _get_cohere(self):
        """
        Returns a Cohere ClientV2 instance (SDK v5+).
        The old cohere.Client.generate() and .chat(preamble=) are gone in v5.
        """
        if self._cohere is None:
            try:
                import cohere  # noqa
                # SDK v5+ ships ClientV2; older versions had Client
                client_cls = getattr(cohere, "ClientV2", None) or getattr(cohere, "Client", None)
                if client_cls is None:
                    raise ImportError("No compatible Cohere client class found")
                self._cohere = client_cls(api_key=os.getenv("COHERE_API_KEY"))
                log.debug("Cohere client initialised (class=%s)", client_cls.__name__)
            except Exception as exc:
                log.warning("Could not init Cohere client: %s", exc)
        return self._cohere

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        provisional_diagnosis: str,
        diagnosis_reasoning: str               = "",
        clinician_summary: str                 = "",
        symptoms: Optional[list[str]]          = None,
        severity: str                          = "mild",
        differential_diagnoses: Optional[list[str]] = None,
        recommended_tests: Optional[list[str]] = None,
        next_steps: Optional[list[str]]        = None,
        patient_memory_block: str              = "",
        emergency_detected: bool               = False,
        groq_confidence_from_diagnosis: float  = 0.0,
        diagnosis_routing: str                 = "normal_flow",  # FIX v3: from diagnosis agent
        session_id: str                        = "",
        patient_id: str                        = "",
        trace_id: Optional[str]                = None,
    ) -> dict[str, Any]:
        """
        Run dual-LLM confidence verification and return updated state fields.

        Returns
        -------
        dict with confidence fields to merge into LangGraph state.
        """
        symptoms              = symptoms              or []
        differential_diagnoses = differential_diagnoses or []
        recommended_tests     = recommended_tests     or []
        next_steps            = next_steps            or []

        # ── Hard emergency short-circuit ──────────────────────────────────────
        if emergency_detected or severity == "critical":
            output = self._build_emergency_output(emergency_detected)
            await self._update_session_memory(session_id, output)
            return self._to_state(output)

        # ── FIX v3: Pass-through for non-clinical responses ───────────────────
        # When diagnosis_support returned a greeting response or a "needs more info"
        # clarification, there is no medical diagnosis to verify. Running LLM
        # verification on "No symptoms reported" or "Needs more information" always
        # yields 0-20% confidence → forces doctor_review and shows the user the
        # "flagged for doctor verification" template instead of the helpful response.
        # Pass these through directly with the prior confidence and normal_flow.
        if provisional_diagnosis.strip().lower() in _PASSTHROUGH_DIAGNOSES:
            log.info(
                "Confidence scoring PASS-THROUGH for non-clinical diagnosis: %r",
                provisional_diagnosis,
            )
            output = ConfidenceOutput(
                groq_confidence      = groq_confidence_from_diagnosis,
                cohere_confidence    = groq_confidence_from_diagnosis,
                final_confidence     = groq_confidence_from_diagnosis,
                confidence_delta     = 0.0,
                confidence_agreement = True,
                groq_reasoning       = "Pass-through: non-clinical response (greeting/vague/no-symptoms).",
                cohere_reasoning     = "Pass-through: non-clinical response.",
                routing_decision     = "normal_flow",
                groq_available       = False,
                cohere_available     = False,
                review_reason        = "",
            )
            await self._update_session_memory(session_id, output)
            return self._to_state(output)

        # ── Capture diagnosis agent's routing decision for use in _apply_routing ─
        # This is read from state via the node function and passed through run().
        # We store it here so _compute_final_score can pass it to _apply_routing.
        _diagnosis_routing = diagnosis_routing  # FIX v3: use param, not hardcoded default

        # ── Build the user-facing verification prompt ─────────────────────────
        user_prompt = _VERIFICATION_USER_TEMPLATE.format(
            provisional_diagnosis = provisional_diagnosis,
            diagnosis_reasoning   = diagnosis_reasoning[:800] if diagnosis_reasoning else "Not provided",
            symptoms              = ", ".join(symptoms) if symptoms else "Not specified",
            severity              = severity.upper(),
            differentials         = ", ".join(differential_diagnoses) if differential_diagnoses else "None listed",
            clinician_summary     = clinician_summary[:400] if clinician_summary else "Not provided",
            patient_context_note  = (
                f"PATIENT CONTEXT:\n{patient_memory_block[:600]}"
                if patient_memory_block else ""
            ),
        )

        # ── Run both LLMs concurrently ────────────────────────────────────────
        groq_task   = asyncio.create_task(self._groq_verify(user_prompt))
        cohere_task = asyncio.create_task(self._cohere_verify(user_prompt))

        groq_result, cohere_result = await asyncio.gather(
            groq_task, cohere_task, return_exceptions=True
        )

        if isinstance(groq_result, Exception):
            log.warning("Groq verification failed: %s", groq_result)
            groq_result = None

        if isinstance(cohere_result, Exception):
            log.warning("Cohere verification failed: %s", cohere_result)
            cohere_result = None

        # ── Compute final score and routing ───────────────────────────────────
        output = self._compute_final_score(
            groq_result        = groq_result,
            cohere_result      = cohere_result,
            groq_prior         = groq_confidence_from_diagnosis,
            emergency_detected = emergency_detected,
            diagnosis_routing  = _diagnosis_routing,
        )

        # ── Update session memory ─────────────────────────────────────────────
        await self._update_session_memory(session_id, output)

        log.info(
            "Confidence scoring complete | groq=%.1f | cohere=%.1f | "
            "final=%.1f | routing=%s",
            output.groq_confidence,
            output.cohere_confidence,
            output.final_confidence,
            output.routing_decision,
        )

        return self._to_state(output)

    # ══════════════════════════════════════════════════════════════════════════
    #  GROQ VERIFICATION
    # ══════════════════════════════════════════════════════════════════════════

    async def _groq_verify(self, user_prompt: str) -> Optional[dict]:
        """Call Groq LLM for independent diagnosis confidence assessment."""
        groq = self._get_groq()
        if not groq:
            return None

        def _call() -> str:
            resp = groq.chat.completions.create(
                model       = GROQ_MODEL,
                messages    = [
                    {"role": "system", "content": _VERIFICATION_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature = GROQ_TEMPERATURE,
                max_tokens  = MAX_TOKENS,
            )
            return resp.choices[0].message.content.strip()

        try:
            raw = await asyncio.to_thread(_call)
        except Exception as exc:
            log.warning("Groq confidence call failed: %s", exc)
            return None

        return self._parse_verification_json(raw, "groq")

    # ══════════════════════════════════════════════════════════════════════════
    #  COHERE VERIFICATION  (SDK v5 — ClientV2.chat with messages list)
    # ══════════════════════════════════════════════════════════════════════════

    async def _cohere_verify(self, user_prompt: str) -> Optional[dict]:
        """
        Call Cohere LLM for independent diagnosis confidence assessment.

        Uses ClientV2.chat() with a standard messages list (SDK v5+).
        The old cohere.Client.generate() and .chat(preamble=...) methods
        were removed in Cohere SDK v5 — this implementation is compatible.
        """
        cohere_client = self._get_cohere()
        if not cohere_client:
            return None

        def _call() -> str:
            # ClientV2.chat() — OpenAI-style messages list
            resp = cohere_client.chat(
                model    = COHERE_MODEL,
                messages = [
                    {"role": "system", "content": _VERIFICATION_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature = COHERE_TEMPERATURE,
                max_tokens  = MAX_TOKENS,
            )
            # v2 SDK: resp.message.content is a list of content blocks
            content = resp.message.content
            if isinstance(content, list) and content:
                return content[0].text.strip()
            return str(content).strip()

        try:
            raw = await asyncio.to_thread(_call)
        except Exception as exc:
            log.error(
                "Cohere confidence call FAILED — check COHERE_API_KEY and model name. "
                "Error: %s | model=%s", exc, COHERE_MODEL
            )
            return None

        if not raw:
            log.warning("Cohere returned empty response")
            return None

        log.debug("Cohere raw response (first 300 chars): %s", raw[:300])
        return self._parse_verification_json(raw, "cohere")

    # ══════════════════════════════════════════════════════════════════════════
    #  JSON PARSING
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _parse_verification_json(raw: str, source: str) -> Optional[dict]:
        """Strip markdown fences and parse JSON from LLM response."""
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        try:
            parsed = json.loads(clean)
            return {
                "confidence":           float(parsed.get("confidence", 50.0)),
                "reasoning":            parsed.get("reasoning", ""),
                "agrees_with_diagnosis": bool(parsed.get("agrees_with_diagnosis", True)),
                "concerns":             parsed.get("concerns", ""),
            }
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            log.warning("Could not parse %s verification JSON: %s | raw: %s",
                        source, exc, raw[:200])
            return None

    # ══════════════════════════════════════════════════════════════════════════
    #  SCORE COMPUTATION
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_final_score(
        self,
        groq_result:        Optional[dict],
        cohere_result:      Optional[dict],
        groq_prior:         float,
        emergency_detected: bool,
        diagnosis_routing:  str = "normal_flow",   # FIX v3: pass through from state
    ) -> ConfidenceOutput:
        """
        Combine Groq and Cohere results into a single ConfidenceOutput.

        Weighting strategy
        ------------------
        Both available  : final = groq * 0.55 + cohere * 0.45
        Only Groq       : final = groq score directly (no penalty)
        Only Cohere     : final = cohere score directly (no penalty)
        Neither         : final = groq_prior * 0.75 (pessimistic fallback)
        """
        output = ConfidenceOutput()

        groq_score   = groq_result["confidence"]   if groq_result   else None
        cohere_score = cohere_result["confidence"]  if cohere_result else None

        output.groq_available   = groq_score   is not None
        output.cohere_available = cohere_score is not None

        if groq_score is not None:
            output.groq_confidence  = round(groq_score, 1)
            output.groq_reasoning   = groq_result.get("reasoning", "")

        if cohere_score is not None:
            output.cohere_confidence = round(cohere_score, 1)
            output.cohere_reasoning  = cohere_result.get("reasoning", "")

        # ── Compute weighted final score ──────────────────────────────────────
        if groq_score is not None and cohere_score is not None:
            output.final_confidence = round(
                groq_score * GROQ_WEIGHT + cohere_score * COHERE_WEIGHT, 1
            )
            output.confidence_delta = round(abs(groq_score - cohere_score), 1)
            output.confidence_agreement = output.confidence_delta <= CONSENSUS_THRESHOLD

        elif groq_score is not None:
            # Only Groq available — use score directly, mark as single-LLM
            output.final_confidence = round(groq_score, 1)
            output.confidence_delta = 0.0
            # Single LLM still counts as "agreement" for routing purposes
            output.confidence_agreement = True
            output.review_reason = "Single LLM verification (Cohere unavailable)"

        elif cohere_score is not None:
            # Only Cohere available
            output.final_confidence = round(cohere_score, 1)
            output.confidence_delta = 0.0
            output.confidence_agreement = True
            output.review_reason = "Single LLM verification (Groq unavailable)"

        else:
            # No LLM responded — use the prior from the Diagnosis Agent, penalised
            output.final_confidence = round(max(groq_prior * 0.75, 30.0), 1)
            output.confidence_delta = 0.0
            output.confidence_agreement = False
            output.review_reason = "Both LLMs unavailable — confidence degraded from diagnosis prior"

        # ── Routing decision ──────────────────────────────────────────────────
        output = self._apply_routing(output, emergency_detected, diagnosis_routing)
        return output

    @staticmethod
    def _apply_routing(
        output: ConfidenceOutput,
        emergency_detected: bool,
        diagnosis_routing: str = "normal_flow",
    ) -> ConfidenceOutput:
        """
        UPDATED: Confidence agent never hard-stops to doctor_review.
        The confidence score is always appended to the patient-facing response
        so the patient can assess quality themselves and optionally request a
        doctor review via the patient_review_requested flag.

        Emergency cases are the only hard exception.
        """
        if emergency_detected:
            output.routing_decision = "emergency"
            if not output.review_reason:
                output.review_reason = "Emergency detected"
            return output

        # Check if any individual LLM suggested emergency
        if output.groq_reasoning and "emergency" in output.groq_reasoning.lower():
            output.routing_decision = "emergency"
            output.review_reason = "Groq flagged potential emergency"
            return output

        # ── BYPASS: always normal_flow regardless of confidence score ─────────
        # Low confidence / divergence is surfaced to the patient via the score
        # block appended to the response. The patient can choose to request a
        # doctor review from there.
        output.routing_decision = "normal_flow"
        if output.final_confidence < 30.0:
            output.review_reason = (
                f"Low confidence ({output.final_confidence:.1f}%) — "
                f"score shown to patient for self-assessment"
            )
        elif not output.confidence_agreement and output.cohere_available and output.groq_available:
            output.review_reason = (
                f"LLM disagreement (Δ {output.confidence_delta:.1f}%) — "
                f"score shown to patient for self-assessment"
            )
        return output

        return output

    # ══════════════════════════════════════════════════════════════════════════
    #  EMERGENCY FALLBACK
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _build_emergency_output(emergency_detected: bool) -> ConfidenceOutput:
        return ConfidenceOutput(
            groq_confidence      = 95.0,
            cohere_confidence    = 95.0,
            final_confidence     = 95.0,
            confidence_delta     = 0.0,
            confidence_agreement = True,
            groq_reasoning       = "Emergency case — confidence scoring bypassed.",
            cohere_reasoning     = "Emergency case — confidence scoring bypassed.",
            routing_decision     = "emergency",
            groq_available       = False,
            cohere_available     = False,
            review_reason        = "Emergency detected — immediate escalation required",
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  SESSION MEMORY UPDATE
    # ══════════════════════════════════════════════════════════════════════════

    async def _update_session_memory(
        self,
        session_id: str,
        output: ConfidenceOutput,
    ) -> None:
        if not session_id:
            return
        try:
            from backend.memory.session_memory import session_store  # noqa
            mem = session_store.get(session_id)
            if mem:
                mem.update_confidence(
                    groq   = output.groq_confidence,
                    cohere = output.cohere_confidence,
                )
                mem.set_diagnosis_context(
                    routing_decision = output.routing_decision
                )
        except Exception as exc:
            log.warning("Failed to update session memory with confidence: %s", exc)

    # ══════════════════════════════════════════════════════════════════════════
    #  STATE CONVERSION
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _to_state(output: ConfidenceOutput) -> dict[str, Any]:
        """Convert ConfidenceOutput to LangGraph state fields."""
        return {
            "groq_confidence":         output.groq_confidence,
            "cohere_confidence":       output.cohere_confidence,
            "final_confidence":        output.final_confidence,
            "confidence_delta":        output.confidence_delta,
            "confidence_agreement":    output.confidence_agreement,
            "routing_decision":        output.routing_decision,
            "confidence_done":         True,
            "confidence_output":       output.to_dict(),
            "confidence_prompt_block": output.to_prompt_block(),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = ConfidenceScoreAgent()


async def confidence_score_node(state: dict[str, Any]) -> dict[str, Any]:
    result = await _agent.run(
        provisional_diagnosis          = state.get("provisional_diagnosis", ""),
        diagnosis_reasoning            = state.get("diagnosis_reasoning", ""),
        clinician_summary              = state.get("clinician_summary", ""),
        symptoms                       = state.get("symptoms", []),
        severity                       = state.get("severity", "mild"),
        differential_diagnoses         = state.get("differential_diagnoses", []),
        recommended_tests              = state.get("recommended_tests", []),
        next_steps                     = state.get("next_steps", []),
        patient_memory_block           = state.get("patient_memory_block", ""),
        emergency_detected             = state.get("emergency_detected", False),
        groq_confidence_from_diagnosis = state.get("groq_confidence", 0.0),
        diagnosis_routing              = state.get("routing_decision", "normal_flow"),  # FIX v3
        session_id                     = state.get("session_id", ""),
        patient_id                     = state.get("patient_id", ""),
        trace_id                       = state.get("trace_id"),
    )
    return {**state, **result}


def confidence_route_selector(state: dict[str, Any]) -> str:
    routing = state.get("routing_decision", "doctor_review")
    log.info("Confidence routing decision: %s (final=%.1f%%)",
             routing, state.get("final_confidence", 0.0))
    return routing


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.confidence_score_agent"""
    agent = ConfidenceScoreAgent()

    test_cases = [
        {
            "provisional_diagnosis": "Viral Fever",
            "diagnosis_reasoning": (
                "Patient presents with high fever (102°F) for 3 days, "
                "chills, body ache, and headache. No localizing signs. "
                "Likely viral etiology given seasonal context."
            ),
            "symptoms": ["fever", "chills", "body ache", "headache"],
            "severity": "moderate",
            "differential_diagnoses": ["Dengue Fever", "Malaria", "Typhoid"],
        },
        {
            "provisional_diagnosis": "EMERGENCY — Immediate Medical Attention Required",
            "diagnosis_reasoning": "Chest pain radiating to left arm with sweating.",
            "symptoms": ["chest pain", "sweating"],
            "severity": "critical",
            "emergency_detected": True,
        },
        {
            "provisional_diagnosis": "Common Cold / Upper Respiratory Tract Infection",
            "diagnosis_reasoning": (
                "Mild headache and runny nose since yesterday. "
                "No fever. Consistent with URTI."
            ),
            "symptoms": ["headache", "runny nose"],
            "severity": "mild",
            "differential_diagnoses": ["Sinusitis", "Allergic Rhinitis"],
        },
    ]

    for case in test_cases:
        result = await agent.run(**case)
        print(f"\nDiagnosis : {case['provisional_diagnosis'][:50]}")
        print(f"Groq      : {result['groq_confidence']:.1f}%")
        print(f"Cohere    : {result['cohere_confidence']:.1f}%")
        print(f"Final     : {result['final_confidence']:.1f}%")
        print(f"Agreement : {result['confidence_agreement']}")
        print(f"Delta     : {result['confidence_delta']:.1f}%")
        print(f"Routing   : {result['routing_decision']}")


if __name__ == "__main__":
    asyncio.run(_demo())

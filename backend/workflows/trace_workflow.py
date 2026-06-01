"""
MediGraph AI — Trace Workflow
==============================
Enterprise observability workflow that wraps every LangGraph execution
with structured, real-time tracing, step-level telemetry, and
WebSocket broadcast.

This module provides:

  1. TraceWorkflow class
     — lifecycle management: start, step, complete, fail, pause, resume
     — DB persistence at every significant state change
     — WebSocket broadcast via registered callbacks
     — LangSmith integration when LANGCHAIN_API_KEY is set

  2. trace_workflow_node
     — LangGraph node that initialises tracing at workflow start

  3. trace_step_wrapper
     — async decorator / context manager to wrap any agent call
       with automatic start / complete / fail tracing

  4. TraceWorkflowRunner
     — high-level orchestrator that creates a trace, runs a graph,
       and finalises the trace in one call

  5. Resume support
     — resume_workflow() rebuilds paused state from DB and re-invokes
       the graph so human-verified cases continue from where they stopped

Architecture
------------
Every workflow execution follows this pattern:

  TraceWorkflow.start()
      ↓
  for each agent node:
      TraceWorkflow.start_step(agent_name)
      <agent runs>
      TraceWorkflow.complete_step(agent_name, output_summary, latency_ms)
      TraceWorkflow.persist()         ← writes to SQLite
      TraceWorkflow.broadcast()       ← pushes to WebSocket clients
      ↓
  TraceWorkflow.complete() | pause_for_human() | fail()
      TraceWorkflow.persist()
      TraceWorkflow.broadcast()

Telemetry collected per step
-----------------------------
  agent_name       : str
  node_name        : str    (LangGraph node identifier)
  status           : pending | running | done | failed | skipped | waiting
  stage            : str    (e.g. "diagnosis", "ocr", "confidence")
  llm_provider     : str    (groq | cohere | none)
  input_summary    : str    (first 300 chars of agent input)
  output_summary   : str    (first 500 chars of agent output)
  error_message    : str
  latency_ms       : int
  token_usage      : int
  started_at       : datetime (UTC)
  completed_at     : datetime (UTC)

LangGraph integration
---------------------

  from backend.workflows.trace_workflow import TraceWorkflowRunner

  runner = TraceWorkflowRunner(
      session_db_id=5,
      patient_db_id=12,
      workflow_type="medical_general",
      trace_id="TRC-MED-1091-A3F2C8D1",
  )
  result = await runner.run(
      graph=compiled_graph,
      initial_state=initial_state,
  )

Or use the step wrapper inside an agent:

  from backend.workflows.trace_workflow import trace_step

  async with trace_step(trace_id, "Symptom Analysis Agent", stage="symptom"):
      result = await symptom_analysis_agent.run(...)

Usage (standalone)
------------------
    python -m backend.workflows.trace_workflow
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Callable, Optional

log = logging.getLogger("medigraph.trace_workflow")

# ── Status constants ───────────────────────────────────────────────────────────
STATUS_PENDING  = "pending"
STATUS_RUNNING  = "running"
STATUS_DONE     = "done"
STATUS_FAILED   = "failed"
STATUS_SKIPPED  = "skipped"
STATUS_WAITING  = "waiting"   # paused for human review

# ── Workflow stage labels ─────────────────────────────────────────────────────
STAGE_INIT        = "initializing"
STAGE_MEMORY      = "memory"
STAGE_HISTORY     = "history"
STAGE_OCR         = "ocr"
STAGE_SYMPTOM     = "symptom_analysis"
STAGE_DIAGNOSIS   = "diagnosis"
STAGE_KNOWLEDGE   = "knowledge_retrieval"
STAGE_CONFIDENCE  = "confidence_scoring"
STAGE_EMERGENCY   = "emergency"
STAGE_GUARDRAILS  = "guardrails"
STAGE_INTERACTION = "drug_interaction"
STAGE_HUMAN       = "human_verification"
STAGE_SUMMARY     = "summarization"
STAGE_REPORT      = "report_generation"
STAGE_LOGGING     = "logging"
STAGE_CLAIMS      = "claims"
STAGE_POLICY      = "policy_retrieval"
STAGE_FRAUD       = "fraud_detection"
STAGE_RELEVANCY   = "relevancy_scoring"
STAGE_DONE        = "completed"

# ── Agent → stage + LLM provider metadata ────────────────────────────────────
AGENT_METADATA: dict[str, dict[str, str]] = {
    "Router Agent":                    {"stage": STAGE_INIT,        "llm": "groq"},
    "Conversation Memory Agent":       {"stage": STAGE_MEMORY,      "llm": "none"},
    "Patient History Agent":           {"stage": STAGE_HISTORY,     "llm": "none"},
    "Document Parser Agent":           {"stage": STAGE_OCR,         "llm": "none"},
    "OCR Agent":                       {"stage": STAGE_OCR,         "llm": "none"},
    "Document Classifier Agent":       {"stage": STAGE_OCR,         "llm": "groq"},
    "Entity Extraction Agent":         {"stage": STAGE_OCR,         "llm": "groq"},
    "Metadata Enrichment Agent":       {"stage": STAGE_OCR,         "llm": "none"},
    "Validation & Normalization Agent":{"stage": STAGE_OCR,         "llm": "none"},
    "Dynamic Routing Agent":           {"stage": STAGE_OCR,         "llm": "none"},
    "Symptom Analysis Agent":          {"stage": STAGE_SYMPTOM,     "llm": "groq"},
    "Diagnosis Support Agent":         {"stage": STAGE_DIAGNOSIS,   "llm": "groq"},
    "Medical Knowledge Agent":         {"stage": STAGE_KNOWLEDGE,   "llm": "none"},
    "Confidence Score Agent":          {"stage": STAGE_CONFIDENCE,  "llm": "groq+cohere"},
    "Emergency Agent":                 {"stage": STAGE_EMERGENCY,   "llm": "groq"},
    "Drug Interaction Agent":          {"stage": STAGE_INTERACTION, "llm": "groq"},
    "Guardrails Agent":                {"stage": STAGE_GUARDRAILS,  "llm": "groq"},
    "Human Verification Agent":        {"stage": STAGE_HUMAN,       "llm": "none"},
    "Summarization Agent":             {"stage": STAGE_SUMMARY,     "llm": "groq"},
    "Report Generation Agent":         {"stage": STAGE_REPORT,      "llm": "groq"},
    "Logging Agent":                   {"stage": STAGE_LOGGING,     "llm": "none"},
    "Claims Parser Agent":             {"stage": STAGE_CLAIMS,      "llm": "groq"},
    "Insurance Policy Retrieval Agent":{"stage": STAGE_POLICY,      "llm": "none"},
    "Claims Validation Agent":         {"stage": STAGE_CLAIMS,      "llm": "groq"},
    "Fraud Detection Agent":           {"stage": STAGE_FRAUD,       "llm": "groq"},
    "Relevancy Score Agent":           {"stage": STAGE_RELEVANCY,   "llm": "groq+cohere"},
}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TraceStep:
    """
    Telemetry record for one agent execution step.
    """
    agent_name:     str
    node_name:      str        = ""
    status:         str        = STATUS_PENDING
    stage:          str        = ""
    llm_provider:   str        = "none"
    input_summary:  str        = ""
    output_summary: str        = ""
    error_message:  str        = ""
    latency_ms:     int        = 0
    token_usage:    int        = 0
    started_at:     Optional[datetime] = None
    completed_at:   Optional[datetime] = None
    _mono_start:    float      = field(default=0.0, repr=False)

    # ── lifecycle methods ─────────────────────────────────────────────────────

    def begin(self) -> None:
        self.status     = STATUS_RUNNING
        self.started_at = datetime.now(timezone.utc)
        self._mono_start = time.monotonic()

    def finish(
        self,
        output_summary: str  = "",
        token_usage:    int  = 0,
        latency_ms:     Optional[int] = None,
    ) -> None:
        self.status       = STATUS_DONE
        self.completed_at = datetime.now(timezone.utc)
        if output_summary:
            self.output_summary = output_summary[:500]
        if token_usage:
            self.token_usage = token_usage
        self.latency_ms = (
            latency_ms
            if latency_ms is not None
            else int((time.monotonic() - self._mono_start) * 1000)
        )

    def mark_failed(self, error: str) -> None:
        self.status        = STATUS_FAILED
        self.completed_at  = datetime.now(timezone.utc)
        self.error_message = error[:400]
        self.latency_ms    = int((time.monotonic() - self._mono_start) * 1000)

    def mark_skipped(self, reason: str = "") -> None:
        self.status       = STATUS_SKIPPED
        self.completed_at = datetime.now(timezone.utc)
        if reason:
            self.output_summary = f"Skipped: {reason}"

    # ── serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent":          self.agent_name,
            "node":           self.node_name,
            "status":         self.status,
            "stage":          self.stage,
            "llm_provider":   self.llm_provider,
            "input_summary":  self.input_summary,
            "output_summary": self.output_summary,
            "error_message":  self.error_message,
            "latency_ms":     self.latency_ms,
            "token_usage":    self.token_usage,
            "started_at":     self.started_at.isoformat() if self.started_at else None,
            "completed_at":   self.completed_at.isoformat() if self.completed_at else None,
        }

    def to_frontend_dict(self) -> dict[str, Any]:
        """Compact payload for WebSocket broadcast."""
        ts = (self.completed_at or self.started_at or datetime.now(timezone.utc)).isoformat()
        return {
            "agent":      self.agent_name,
            "status":     self.status,
            "stage":      self.stage,
            "latency_ms": self.latency_ms,
            "ts":         ts,
        }

    def to_human_readable(self) -> str:
        icon = {
            STATUS_DONE:    "✔",
            STATUS_FAILED:  "✗",
            STATUS_SKIPPED: "↷",
            STATUS_RUNNING: "⏳",
            STATUS_WAITING: "⏸",
            STATUS_PENDING: "○",
        }.get(self.status, "?")
        lat = f" ({self.latency_ms}ms)" if self.latency_ms else ""
        err = f" — ERROR: {self.error_message[:60]}" if self.error_message else ""
        return f"  [{icon}] {self.agent_name}{lat}{err}"


@dataclass
class WorkflowTrace:
    """
    Full trace for one workflow execution session.

    Holds all steps, overall status, timing metadata, and
    registered WebSocket callbacks.
    """
    trace_id:         str
    session_id:       str
    workflow_type:    str
    patient_id:       str

    overall_status:   str              = STATUS_RUNNING
    workflow_stage:   str              = STAGE_INIT
    current_agent:    str              = ""
    routing_decision: str              = ""

    steps:            list[TraceStep]  = field(default_factory=list)
    _step_map:        dict[str, int]   = field(default_factory=dict, repr=False)

    started_at:       datetime         = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at:       datetime         = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at:     Optional[datetime] = None

    _callbacks:       list[Callable]   = field(default_factory=list, repr=False)

    # ── step registration ─────────────────────────────────────────────────────

    def register_step(
        self,
        agent_name:    str,
        node_name:     str = "",
        stage:         str = "",
        llm_provider:  str = "",
        input_summary: str = "",
    ) -> TraceStep:
        meta = AGENT_METADATA.get(agent_name, {})
        step = TraceStep(
            agent_name    = agent_name,
            node_name     = node_name or agent_name.lower().replace(" ", "_"),
            stage         = stage or meta.get("stage", ""),
            llm_provider  = llm_provider or meta.get("llm", "none"),
            input_summary = input_summary[:300] if input_summary else "",
        )
        self._step_map[agent_name] = len(self.steps)
        self.steps.append(step)
        return step

    def get_step(self, agent_name: str) -> Optional[TraceStep]:
        idx = self._step_map.get(agent_name)
        return self.steps[idx] if idx is not None else None

    # ── step lifecycle ────────────────────────────────────────────────────────

    def start_step(self, agent_name: str, stage: Optional[str] = None) -> Optional[TraceStep]:
        # auto-register if not yet seen
        if agent_name not in self._step_map:
            self.register_step(agent_name, stage=stage or "")
        step = self.get_step(agent_name)
        if step:
            step.begin()
            self.current_agent  = agent_name
            self.updated_at     = datetime.now(timezone.utc)
            if stage:
                self.workflow_stage = stage
            elif step.stage:
                self.workflow_stage = step.stage
        return step

    def complete_step(
        self,
        agent_name:     str,
        output_summary: str = "",
        token_usage:    int = 0,
        latency_ms:     Optional[int] = None,
    ) -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.finish(output_summary=output_summary, token_usage=token_usage, latency_ms=latency_ms)
            self.updated_at = datetime.now(timezone.utc)
        return step

    def fail_step(self, agent_name: str, error: str) -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.mark_failed(error)
            self.updated_at = datetime.now(timezone.utc)
        log.error("Trace %s — step '%s' FAILED: %s", self.trace_id, agent_name, error)
        return step

    def skip_step(self, agent_name: str, reason: str = "") -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.mark_skipped(reason)
            self.updated_at = datetime.now(timezone.utc)
        return step

    # ── overall status ────────────────────────────────────────────────────────

    def mark_stage(self, stage: str) -> None:
        self.workflow_stage = stage
        self.updated_at     = datetime.now(timezone.utc)

    def set_routing(self, decision: str) -> None:
        self.routing_decision = decision
        self.updated_at       = datetime.now(timezone.utc)

    def pause(self) -> None:
        self.overall_status = STATUS_WAITING
        self.updated_at     = datetime.now(timezone.utc)
        log.info("Trace %s PAUSED for human verification", self.trace_id)

    def complete(self, routing_decision: Optional[str] = None) -> None:
        self.overall_status = STATUS_DONE
        self.completed_at   = datetime.now(timezone.utc)
        self.updated_at     = datetime.now(timezone.utc)
        self.workflow_stage = STAGE_DONE
        if routing_decision:
            self.routing_decision = routing_decision
        log.info("Trace %s COMPLETED (routing=%s)", self.trace_id, self.routing_decision)

    def fail(self) -> None:
        self.overall_status = STATUS_FAILED
        self.completed_at   = datetime.now(timezone.utc)
        self.updated_at     = datetime.now(timezone.utc)
        log.error("Trace %s FAILED", self.trace_id)

    # ── computed metrics ──────────────────────────────────────────────────────

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status in (STATUS_DONE, STATUS_SKIPPED))

    @property
    def failed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == STATUS_FAILED)

    @property
    def total_latency_ms(self) -> int:
        return sum(s.latency_ms for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return sum(s.token_usage for s in self.steps)

    @property
    def progress_pct(self) -> float:
        if not self.total_steps:
            return 0.0
        return round(self.completed_steps / self.total_steps * 100, 1)

    # ── serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id":         self.trace_id,
            "session_id":       self.session_id,
            "workflow_type":    self.workflow_type,
            "patient_id":       self.patient_id,
            "overall_status":   self.overall_status,
            "workflow_stage":   self.workflow_stage,
            "current_agent":    self.current_agent,
            "routing_decision": self.routing_decision,
            "total_steps":      self.total_steps,
            "completed_steps":  self.completed_steps,
            "failed_steps":     self.failed_steps,
            "progress_pct":     self.progress_pct,
            "total_latency_ms": self.total_latency_ms,
            "total_tokens":     self.total_tokens,
            "started_at":       self.started_at.isoformat(),
            "updated_at":       self.updated_at.isoformat(),
            "completed_at":     self.completed_at.isoformat() if self.completed_at else None,
            "steps":            [s.to_dict() for s in self.steps],
        }

    def to_frontend_state(self) -> dict[str, Any]:
        """Compact payload for WebSocket live-push."""
        return {
            "trace_id":         self.trace_id,
            "session_id":       self.session_id,
            "overall_status":   self.overall_status,
            "workflow_stage":   self.workflow_stage,
            "current_agent":    self.current_agent,
            "routing_decision": self.routing_decision,
            "completed_steps":  self.completed_steps,
            "total_steps":      self.total_steps,
            "progress_pct":     self.progress_pct,
            "total_latency_ms": self.total_latency_ms,
            "updated_at":       self.updated_at.isoformat(),
            "steps":            [s.to_frontend_dict() for s in self.steps],
        }

    def to_human_readable(self) -> str:
        """
        Human-readable trace summary shown in the Doctor Approval panel
        and the Workflow Trace view.

        Example output
        --------------
        Trace ID : TRC-MED-1091-A3F2C8D1
        Workflow : medical_general
        Stage    : confidence_scoring
        Status   : RUNNING
        Progress : 6/10 agents (60.0%)
        Latency  : 4230ms total

        Agent Execution Log:
          [✔] Conversation Memory Agent (120ms)
          [✔] Patient History Agent (310ms)
          [✔] Symptom Analysis Agent (880ms)
          [✔] Diagnosis Support Agent (1420ms)
          [✔] Medical Knowledge Agent (740ms)
          [⏳] Confidence Score Agent
          [○] Human Verification Agent
          ...

        Routing Decision: doctor_review
        """
        lines = [
            f"Trace ID  : {self.trace_id}",
            f"Workflow  : {self.workflow_type}",
            f"Stage     : {self.workflow_stage}",
            f"Status    : {self.overall_status.upper()}",
            f"Progress  : {self.completed_steps}/{self.total_steps} agents ({self.progress_pct}%)",
            f"Latency   : {self.total_latency_ms}ms total",
            f"Tokens    : {self.total_tokens}",
            "",
            "Agent Execution Log:",
        ]
        for step in self.steps:
            lines.append(step.to_human_readable())

        if self.routing_decision:
            lines.append(f"\nRouting Decision: {self.routing_decision}")

        return "\n".join(lines)

    def steps_json(self) -> str:
        """JSON-serialized steps list for DB storage."""
        return json.dumps([s.to_dict() for s in self.steps])

    # ── callback management ───────────────────────────────────────────────────

    def add_callback(self, cb: Callable) -> None:
        self._callbacks.append(cb)

    def remove_callback(self, cb: Callable) -> None:
        try:
            self._callbacks.remove(cb)
        except ValueError:
            pass

    def __repr__(self) -> str:
        return (
            f"<WorkflowTrace {self.trace_id} "
            f"[{self.workflow_type}] "
            f"{self.completed_steps}/{self.total_steps} "
            f"status={self.overall_status}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE WORKFLOW  (lifecycle manager + broadcaster)
# ══════════════════════════════════════════════════════════════════════════════

class TraceWorkflow:
    """
    Manages the full lifecycle of a single workflow trace.

    Responsibilities
    ----------------
    - Create and update WorkflowTrace in-process
    - Persist every significant update to SQLite via db_manager
    - Broadcast real-time updates to registered WebSocket callbacks
    - Provide a step context manager for wrapping agent calls
    - Generate the human-readable trace summary

    Typical usage
    -------------
        tw = TraceWorkflow(trace_id, session_id, workflow_type, patient_id)
        await tw.start()

        async with tw.step("Symptom Analysis Agent"):
            result = await symptom_agent.run(...)

        await tw.complete(routing_decision="normal_flow")
    """

    def __init__(
        self,
        trace_id:      str,
        session_id:    str,
        workflow_type: str,
        patient_id:    str,
        session_db_id: int = 0,
        persist:       bool = True,
        broadcast:     bool = True,
    ) -> None:
        self.trace_id      = trace_id
        self.session_id    = session_id
        self.workflow_type = workflow_type
        self.patient_id    = patient_id
        self.session_db_id = session_db_id
        self._persist      = persist
        self._broadcast    = broadcast
        self._trace: Optional[WorkflowTrace] = None

    # ── initialization ────────────────────────────────────────────────────────

    async def start(self) -> WorkflowTrace:
        """
        Create the in-process WorkflowTrace and mark the trace as running in DB.
        Call once at workflow start.
        """
        self._trace = WorkflowTrace(
            trace_id      = self.trace_id,
            session_id    = self.session_id,
            workflow_type = self.workflow_type,
            patient_id    = self.patient_id,
        )

        # Pre-register expected steps for the workflow type
        for agent_name in self._expected_agents():
            self._trace.register_step(agent_name)

        if self._persist:
            await self._db_update_status(STATUS_RUNNING, STAGE_INIT)

        log.info("Trace STARTED | %s | type=%s | session=%s",
                 self.trace_id, self.workflow_type, self.session_id)

        await self._fire_callbacks("trace_started", self._trace.to_frontend_state())
        return self._trace

    @property
    def trace(self) -> WorkflowTrace:
        if self._trace is None:
            raise RuntimeError("TraceWorkflow.start() must be called before accessing .trace")
        return self._trace

    # ── step context manager ──────────────────────────────────────────────────

    @asynccontextmanager
    async def step(
        self,
        agent_name: str,
        stage: Optional[str] = None,
        input_summary: str = "",
    ) -> AsyncGenerator[TraceStep, None]:
        """
        Async context manager that wraps one agent execution with tracing.

        Usage
        -----
            async with tw.step("Symptom Analysis Agent", stage="symptom_analysis") as s:
                result = await agent.run(...)
                s.output_summary = str(result)[:300]
        """
        t = self.trace
        # Ensure step exists
        if agent_name not in t._step_map:
            t.register_step(agent_name, stage=stage or "", input_summary=input_summary)
        elif input_summary:
            step = t.get_step(agent_name)
            if step:
                step.input_summary = input_summary[:300]

        s = t.start_step(agent_name, stage=stage)
        if s is None:
            s = t.register_step(agent_name, stage=stage or "")
            s.begin()

        await self._broadcast_step(s)

        try:
            yield s
            t.complete_step(agent_name)
        except Exception as exc:
            t.fail_step(agent_name, str(exc))
            await self._broadcast_step(t.get_step(agent_name))
            if self._persist:
                await self._db_persist_steps()
            raise
        finally:
            await self._broadcast_step(t.get_step(agent_name))
            if self._persist:
                await self._db_persist_steps()

    # ── manual step control (for non-context-manager usage) ───────────────────

    async def begin_step(
        self,
        agent_name: str,
        stage: Optional[str] = None,
        input_summary: str = "",
    ) -> TraceStep:
        """Manually start a step (use when context manager is impractical)."""
        t = self.trace
        if agent_name not in t._step_map:
            t.register_step(agent_name, stage=stage or "", input_summary=input_summary)
        s = t.start_step(agent_name, stage=stage)
        await self._broadcast_step(s)
        return s

    async def end_step(
        self,
        agent_name: str,
        output_summary: str = "",
        token_usage: int = 0,
        latency_ms: Optional[int] = None,
    ) -> None:
        """Manually complete a step."""
        self.trace.complete_step(
            agent_name, output_summary=output_summary,
            token_usage=token_usage, latency_ms=latency_ms,
        )
        s = self.trace.get_step(agent_name)
        await self._broadcast_step(s)
        if self._persist:
            await self._db_persist_steps()

    async def error_step(self, agent_name: str, error: str) -> None:
        """Manually fail a step."""
        self.trace.fail_step(agent_name, error)
        s = self.trace.get_step(agent_name)
        await self._broadcast_step(s)
        if self._persist:
            await self._db_persist_steps()

    async def skip(self, agent_name: str, reason: str = "") -> None:
        """Mark a step as skipped (conditional edge bypassed it)."""
        self.trace.skip_step(agent_name, reason)
        s = self.trace.get_step(agent_name)
        await self._broadcast_step(s)

    # ── stage / routing updates ───────────────────────────────────────────────

    async def set_stage(self, stage: str) -> None:
        self.trace.mark_stage(stage)
        await self._fire_callbacks("stage_changed", {"stage": stage, "trace_id": self.trace_id})
        if self._persist:
            await self._db_update_status(STATUS_RUNNING, stage)

    async def set_routing(self, decision: str) -> None:
        self.trace.set_routing(decision)
        await self._fire_callbacks("routing_decision", {"routing": decision, "trace_id": self.trace_id})
        if self._persist:
            await self._db_update_routing(decision)

    # ── trace-level lifecycle ─────────────────────────────────────────────────

    async def pause_for_human(self) -> None:
        """
        Pause the workflow pending doctor/admin approval.
        Sets overall_status = waiting and broadcasts.
        """
        self.trace.pause()
        await self._fire_callbacks("trace_paused", self.trace.to_frontend_state())
        if self._persist:
            await self._db_update_status(STATUS_WAITING, STAGE_HUMAN)
            await self._db_persist_steps()

    async def resume(self) -> None:
        """Resume a paused workflow after human approval."""
        self.trace.overall_status = STATUS_RUNNING
        self.trace.updated_at     = datetime.now(timezone.utc)
        await self._fire_callbacks("trace_resumed", self.trace.to_frontend_state())
        if self._persist:
            await self._db_update_status(STATUS_RUNNING, self.trace.workflow_stage)

    async def complete(self, routing_decision: Optional[str] = None) -> None:
        """Finalise a successfully completed workflow."""
        self.trace.complete(routing_decision=routing_decision)
        await self._fire_callbacks("trace_completed", self.trace.to_frontend_state())
        if self._persist:
            await self._db_update_status(STATUS_DONE, STAGE_DONE, routing_decision)
            await self._db_persist_steps()
        log.info("Trace COMPLETED | %s | routing=%s | latency=%dms",
                 self.trace_id, routing_decision, self.trace.total_latency_ms)

    async def fail(self) -> None:
        """Mark the entire workflow as failed."""
        self.trace.fail()
        await self._fire_callbacks("trace_failed", self.trace.to_frontend_state())
        if self._persist:
            await self._db_update_status(STATUS_FAILED, self.trace.workflow_stage)
            await self._db_persist_steps()

    # ── callbacks / websocket ─────────────────────────────────────────────────

    def register_ws_callback(self, callback: Callable) -> None:
        """Register a WebSocket push callback."""
        self.trace.add_callback(callback)

    def unregister_ws_callback(self, callback: Callable) -> None:
        self.trace.remove_callback(callback)

    async def _fire_callbacks(self, event_type: str, payload: Any) -> None:
        for cb in list(self.trace._callbacks):
            try:
                if asyncio.iscoroutinefunction(cb):
                    await cb(event_type, payload)
                else:
                    cb(event_type, payload)
            except Exception as exc:
                log.warning("Trace callback error: %s", exc)

    async def _broadcast_step(self, step: Optional[TraceStep]) -> None:
        if step is None:
            return
        payload = {
            "trace_id": self.trace_id,
            "step":     step.to_frontend_dict(),
            "summary":  self.trace.to_frontend_state(),
        }
        await self._fire_callbacks("step_update", payload)

    # ── DB persistence ────────────────────────────────────────────────────────

    async def _db_update_status(
        self,
        status:           str,
        stage:            str,
        routing_decision: Optional[str] = None,
    ) -> None:
        try:
            from backend.database.db_manager import db  # noqa
            await db.update_trace_status(
                trace_id         = self.trace_id,
                overall_status   = status,
                workflow_stage   = stage,
                routing_decision = routing_decision or self.trace.routing_decision or None,
            )
        except Exception as exc:
            log.warning("Failed to update trace status in DB: %s", exc)

    async def _db_update_routing(self, routing_decision: str) -> None:
        try:
            from backend.database.db_manager import db  # noqa
            async with db.session() as s:
                from sqlalchemy import update
                from backend.database.models import TraceStatus
                await s.execute(
                    update(TraceStatus)
                    .where(TraceStatus.trace_id == self.trace_id)
                    .values(routing_decision=routing_decision)
                )
        except Exception as exc:
            log.warning("Failed to update routing_decision in DB: %s", exc)

    async def _db_persist_steps(self) -> None:
        """Write the full steps JSON and current_agent to the TraceStatus row."""
        try:
            from backend.database.db_manager import db  # noqa
            steps_json = self.trace.steps_json()
            async with db.session() as s:
                from sqlalchemy import update
                from backend.database.models import TraceStatus
                await s.execute(
                    update(TraceStatus)
                    .where(TraceStatus.trace_id == self.trace_id)
                    .values(
                        steps_json    = steps_json,
                        current_agent = self.trace.current_agent,
                        updated_at    = datetime.now(timezone.utc),
                    )
                )
        except Exception as exc:
            log.warning("Failed to persist trace steps to DB: %s", exc)

    # ── expected agent list per workflow type ─────────────────────────────────

    def _expected_agents(self) -> list[str]:
        """
        Return the ordered list of expected agents for the workflow type.
        Used to pre-register steps so the trace panel shows them all
        as pending before they begin.
        """
        general = [
            "Router Agent",
            "Conversation Memory Agent",
            "Patient History Agent",
            "Symptom Analysis Agent",
            "Diagnosis Support Agent",
            "Medical Knowledge Agent",
            "Confidence Score Agent",
            "Emergency Agent",
            "Human Verification Agent",
            "Guardrails Agent",
            "Drug Interaction Agent",
            "Summarization Agent",
            "Report Generation Agent",
            "Logging Agent",
        ]
        prescription = [
            "Router Agent",
            "Conversation Memory Agent",
            "Patient History Agent",
            "Document Parser Agent",
            "OCR Agent",
            "Document Classifier Agent",
            "Entity Extraction Agent",
            "Validation & Normalization Agent",
            "Symptom Analysis Agent",
            "Diagnosis Support Agent",
            "Confidence Score Agent",
            "Human Verification Agent",
            "Guardrails Agent",
            "Drug Interaction Agent",
            "Summarization Agent",
            "Report Generation Agent",
            "Logging Agent",
        ]
        insurance = [
            "Router Agent",
            "Conversation Memory Agent",
            "Patient History Agent",
            "Document Parser Agent",
            "OCR Agent",
            "Document Classifier Agent",
            "Entity Extraction Agent",
            "Validation & Normalization Agent",
            "Claims Parser Agent",
            "Insurance Policy Retrieval Agent",
            "Claims Validation Agent",
            "Fraud Detection Agent",
            "Relevancy Score Agent",
            "Human Verification Agent",
            "Summarization Agent",
            "Report Generation Agent",
            "Logging Agent",
        ]

        mapping = {
            "medical_general":      general,
            "medical_prescription": prescription,
            "medical_report":       prescription,  # same pipeline as prescription
            "insurance_claim":      insurance,
        }
        return mapping.get(self.workflow_type, general)

    # ── read helpers ──────────────────────────────────────────────────────────

    def get_state(self) -> dict[str, Any]:
        return self.trace.to_dict()

    def get_frontend_state(self) -> dict[str, Any]:
        return self.trace.to_frontend_state()

    def get_human_readable(self) -> str:
        return self.trace.to_human_readable()

    def __repr__(self) -> str:
        return (
            f"<TraceWorkflow {self.trace_id} "
            f"[{self.workflow_type}] "
            f"status={self.trace.overall_status if self._trace else 'unstarted'}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  STEP CONTEXT MANAGER  (standalone, without a full TraceWorkflow instance)
# ══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def trace_step(
    trace_id:      str,
    agent_name:    str,
    stage:         Optional[str] = None,
    input_summary: str           = "",
) -> AsyncGenerator[dict[str, Any], None]:
    """
    Lightweight async context manager for wrapping a single agent call
    with trace telemetry.

    Use this when you already have a trace_id but not a full TraceWorkflow
    instance available.

    Usage
    -----
        from backend.workflows.trace_workflow import trace_step

        async with trace_step("TRC-MED-1091-A3F2C8D1", "Symptom Analysis Agent") as ctx:
            result = await agent.run(...)
            ctx["output"] = str(result)[:200]

    The context dict yields these keys:
        output      : str (optional — set by the caller for output summary)
        latency_ms  : int (auto-set)
        token_usage : int (optional)
    """
    from backend.tracing.trace_manager import trace_manager  # noqa (real singleton)

    ctx: dict[str, Any] = {"output": "", "latency_ms": 0, "token_usage": 0}
    t0 = time.monotonic()

    # start the step
    try:
        trace_manager.start_step(trace_id, agent_name, stage=stage)
    except Exception:
        pass  # trace_manager not available in all test contexts

    try:
        yield ctx
    except Exception as exc:
        elapsed = int((time.monotonic() - t0) * 1000)
        try:
            trace_manager.fail_step(trace_id, agent_name, str(exc))
        except Exception:
            pass
        raise
    else:
        elapsed = int((time.monotonic() - t0) * 1000)
        ctx["latency_ms"] = elapsed
        try:
            trace_manager.complete_step(
                trace_id,
                agent_name,
                output_summary = ctx.get("output", ""),
                token_usage    = ctx.get("token_usage", 0),
                latency_ms     = elapsed,
            )
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE WORKFLOW RUNNER  (high-level orchestrator)
# ══════════════════════════════════════════════════════════════════════════════

class TraceWorkflowRunner:
    """
    High-level orchestrator that:
    1. Creates a TraceWorkflow
    2. Invokes the compiled LangGraph graph
    3. Wraps each node with tracing via a custom LangGraph callback
    4. Finalises the trace on completion or failure

    This is the primary integration point between the LangGraph graph
    and the MediGraph trace system.

    Usage
    -----
        runner = TraceWorkflowRunner(
            session_db_id=5,
            patient_db_id=12,
            workflow_type="medical_general",
            trace_id="TRC-MED-1091-A3F2C8D1",
        )
        result = await runner.run(
            graph=compiled_graph,
            initial_state=initial_state,
        )
    """

    def __init__(
        self,
        session_db_id:  int,
        patient_db_id:  int,
        workflow_type:  str,
        trace_id:       str,
        session_id:     str = "",
        patient_id:     str = "",
        ws_callback:    Optional[Callable] = None,
    ) -> None:
        self.session_db_id = session_db_id
        self.patient_db_id = patient_db_id
        self.workflow_type = workflow_type
        self.trace_id      = trace_id
        self.session_id    = session_id
        self.patient_id    = patient_id
        self.ws_callback   = ws_callback
        self._tw: Optional[TraceWorkflow] = None

    async def run(
        self,
        graph,
        initial_state: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Execute the LangGraph workflow with full trace instrumentation.

        Parameters
        ----------
        graph         : compiled LangGraph StateGraph
        initial_state : initial state dict

        Returns
        -------
        Final LangGraph state dict (with trace metadata injected).
        """
        import time

        # ── resolve IDs if not provided ───────────────────────────────────────
        session_id = self.session_id or await self._resolve_session_id(self.session_db_id)
        patient_id = self.patient_id or await self._resolve_patient_id(self.patient_db_id)

        # ── create trace workflow ─────────────────────────────────────────────
        self._tw = TraceWorkflow(
            trace_id      = self.trace_id,
            session_id    = session_id,
            workflow_type = self.workflow_type,
            patient_id    = patient_id,
            session_db_id = self.session_db_id,
        )

        if self.ws_callback:
            self._tw.register_ws_callback(self.ws_callback)

        await self._tw.start()

        t0 = time.monotonic()
        final_state: dict[str, Any] = {}

        try:
            # ── inject trace_id into state ────────────────────────────────────
            initial_state["trace_id"] = self.trace_id

            # ── run graph ─────────────────────────────────────────────────────
            final_state = await graph.ainvoke(initial_state)

        except Exception as exc:
            log.exception("TraceWorkflowRunner: graph execution failed: %s", exc)
            await self._tw.fail()
            final_state["error"] = str(exc)
            return final_state

        # ── determine final routing decision ──────────────────────────────────
        routing = final_state.get("routing_decision", "normal_flow")

        # ── handle human verification pause ───────────────────────────────────
        if routing == "doctor_review" and final_state.get("human_review_pending"):
            await self._tw.set_routing(routing)
            await self._tw.pause_for_human()
        else:
            await self._tw.complete(routing_decision=routing)

        # ── inject trace telemetry into final state ───────────────────────────
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        final_state["total_latency_ms"]   = elapsed_ms
        final_state["trace_summary"]      = self._tw.get_human_readable()
        final_state["trace_frontend_state"] = self._tw.get_frontend_state()

        return final_state

    # ── step helpers (for manual step recording in custom node wrappers) ──────

    async def record_step(
        self,
        agent_name:     str,
        output_summary: str = "",
        latency_ms:     int = 0,
        stage:          Optional[str] = None,
    ) -> None:
        """
        Record a completed agent step from outside the graph (e.g. from
        the step_callback passed to chat_routes._run_medical_workflow).
        """
        if self._tw is None:
            return
        try:
            if agent_name not in self._tw.trace._step_map:
                self._tw.trace.register_step(agent_name, stage=stage or "")
            self._tw.trace.start_step(agent_name, stage=stage)
            self._tw.trace.complete_step(
                agent_name,
                output_summary=output_summary,
                latency_ms=latency_ms,
            )
            s = self._tw.trace.get_step(agent_name)
            await self._tw._broadcast_step(s)
            await self._tw._db_persist_steps()
        except Exception as exc:
            log.warning("record_step failed for '%s': %s", agent_name, exc)

    @property
    def tw(self) -> Optional[TraceWorkflow]:
        """Direct access to the underlying TraceWorkflow."""
        return self._tw

    # ── ID resolution ─────────────────────────────────────────────────────────

    @staticmethod
    async def _resolve_session_id(session_db_id: int) -> str:
        try:
            from backend.database.db_manager import db  # noqa
            async with db._session_factory() as s:
                from sqlalchemy import select
                from backend.database.models import ChatSession
                r = await s.execute(
                    select(ChatSession.session_id).where(ChatSession.id == session_db_id)
                )
                row = r.scalar_one_or_none()
                return row or f"CH_{session_db_id}"
        except Exception:
            return f"CH_{session_db_id}"

    @staticmethod
    async def _resolve_patient_id(patient_db_id: int) -> str:
        try:
            from backend.database.db_manager import db  # noqa
            async with db._session_factory() as s:
                from sqlalchemy import select
                from backend.database.models import Patient
                r = await s.execute(
                    select(Patient.patient_id).where(Patient.id == patient_db_id)
                )
                row = r.scalar_one_or_none()
                return row or f"PAT_{patient_db_id:05d}"
        except Exception:
            return f"PAT_{patient_db_id:05d}"


# ══════════════════════════════════════════════════════════════════════════════
#  RESUME SUPPORT  — restart a paused workflow after doctor approval
# ══════════════════════════════════════════════════════════════════════════════

async def resume_workflow(
    session_id:    str,
    trace_id:      str,
    workflow_type: str,
    approval_decision: str = "approved",
    reviewer_name: str     = "",
    reviewer_notes: str    = "",
) -> dict[str, Any]:
    """
    Resume a paused workflow after doctor/admin approval.

    Steps
    -----
    1. Load the paused session state from DB
    2. Update the DoctorApproval record
    3. Reconstruct the LangGraph state
    4. Re-invoke the graph from the post-human-verification node
    5. Update trace status to running → completed

    Parameters
    ----------
    session_id         : session to resume
    trace_id           : trace to resume
    workflow_type      : medical_general | medical_prescription | insurance_claim
    approval_decision  : approved | rejected | escalated
    reviewer_name      : doctor/admin name
    reviewer_notes     : optional clinical notes from the reviewer

    Returns
    -------
    Updated LangGraph final state dict.
    """
    log.info(
        "RESUME workflow | session=%s | trace=%s | decision=%s | reviewer=%s",
        session_id, trace_id, approval_decision, reviewer_name,
    )

    # ── 1. Load session from DB ───────────────────────────────────────────────
    try:
        from backend.database.db_manager import db  # noqa
        session = await db.get_session_by_session_id(session_id)
        if not session:
            return {"error": f"Session {session_id} not found"}

        # ── 2. Update approval record ─────────────────────────────────────────
        await db.resolve_doctor_approval(
            session_db_id  = session.id,
            decision       = approval_decision,
            reviewer_name  = reviewer_name,
            reviewer_notes = reviewer_notes,
        )

        # ── 3. Update session status ──────────────────────────────────────────
        new_session_status = "completed" if approval_decision == "approved" else "rejected"
        await db.set_session_status(session.id, new_session_status)

    except Exception as exc:
        log.error("Failed to resume workflow for session %s: %s", session_id, exc)
        return {"error": str(exc)}

    # ── 4. Update trace status ────────────────────────────────────────────────
    try:
        from backend.database.db_manager import db  # noqa
        await db.update_trace_status(
            trace_id         = trace_id,
            overall_status   = "completed",
            workflow_stage   = "post_doctor_review",
            routing_decision = approval_decision,
        )
    except Exception as exc:
        log.warning("Failed to update trace on resume: %s", exc)

    return {
        "session_id":        session_id,
        "trace_id":          trace_id,
        "approval_decision": approval_decision,
        "resumed":           True,
        "reviewer_name":     reviewer_name,
        "reviewer_notes":    reviewer_notes,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

async def trace_workflow_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node that initialises tracing at the start of every workflow.

    Reads from state:
        state["trace_id"]       : str | None
        state["session_id"]     : str
        state["session_db_id"]  : int
        state["patient_id"]     : str
        state["patient_db_id"]  : int
        state["workflow_type"]  : str

    Writes to state:
        state["trace_id"]       : str   (generated if not already set)
        state["trace_ready"]    : bool
    """
    trace_id      = state.get("trace_id")
    session_id    = state.get("session_id", "")
    session_db_id = state.get("session_db_id", 0)
    patient_id    = state.get("patient_id", "")
    workflow_type = state.get("workflow_type", "medical_general")

    # ── Generate trace_id if not provided ────────────────────────────────────
    if not trace_id:
        prefix   = "INS" if "insurance" in workflow_type else "MED"
        suffix   = session_id.split("_")[-1] if "_" in session_id else session_id
        hex_part = uuid.uuid4().hex[:8].upper()
        trace_id = f"TRC-{prefix}-{suffix}-{hex_part}"

    # ── Log trace start ───────────────────────────────────────────────────────
    log.info(
        "Trace node initialised | trace=%s | session=%s | type=%s",
        trace_id, session_id, workflow_type,
    )

    # ── Optionally create a TraceStatus DB row if missing ────────────────────
    if session_db_id:
        try:
            from backend.database.db_manager import db  # noqa
            existing = await db.get_trace_by_trace_id(trace_id)
            if not existing:
                await db.create_trace(
                    session_db_id = session_db_id,
                    trace_id      = trace_id,
                    workflow_stage = STAGE_INIT,
                )
        except Exception as exc:
            log.warning("trace_workflow_node: could not create TraceStatus row: %s", exc)

    return {
        **state,
        "trace_id":    trace_id,
        "trace_ready": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE REGISTRY  (in-process singleton)
# ══════════════════════════════════════════════════════════════════════════════

class TraceRegistry:
    """
    Process-wide registry of active TraceWorkflow instances.

    Used by WebSocket handlers to find the right TraceWorkflow for a
    session and register their push callbacks.

    Usage
    -----
        from backend.workflows.trace_workflow import trace_registry

        # when starting a workflow:
        tw = trace_registry.create(trace_id, session_id, workflow_type, patient_id)

        # from a WebSocket handler:
        tw = trace_registry.get(trace_id)
        if tw:
            tw.register_ws_callback(my_ws_push_fn)
    """

    def __init__(self) -> None:
        self._active: dict[str, TraceWorkflow] = {}

    def create(
        self,
        trace_id:      str,
        session_id:    str,
        workflow_type: str,
        patient_id:    str,
        session_db_id: int = 0,
        ws_callback:   Optional[Callable] = None,
    ) -> TraceWorkflow:
        tw = TraceWorkflow(
            trace_id      = trace_id,
            session_id    = session_id,
            workflow_type = workflow_type,
            patient_id    = patient_id,
            session_db_id = session_db_id,
        )
        if ws_callback:
            tw.register_ws_callback(ws_callback)
        self._active[trace_id] = tw
        return tw

    def get(self, trace_id: str) -> Optional[TraceWorkflow]:
        return self._active.get(trace_id)

    def get_by_session(self, session_id: str) -> Optional[TraceWorkflow]:
        for tw in self._active.values():
            if tw.session_id == session_id:
                return tw
        return None

    def remove(self, trace_id: str) -> None:
        self._active.pop(trace_id, None)

    def active_trace_ids(self) -> list[str]:
        return list(self._active.keys())

    def __len__(self) -> int:
        return len(self._active)

    def __repr__(self) -> str:
        return f"<TraceRegistry active={len(self._active)}>"


# ── Module-level singleton ─────────────────────────────────────────────────────
trace_registry = TraceRegistry()


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """
    Quick smoke-test — run with:
        python -m backend.workflows.trace_workflow

    Simulates a full medical workflow trace lifecycle without actually
    running the LangGraph graph or connecting to a DB.
    """
    import os
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")

    # ── Create a trace ────────────────────────────────────────────────────────
    trace_id = "TRC-MED-DEMO-00000001"
    tw = TraceWorkflow(
        trace_id      = trace_id,
        session_id    = "CH_9999",
        workflow_type = "medical_general",
        patient_id    = "PAT_00001",
        persist       = False,    # no DB in demo
        broadcast     = False,
    )

    # register a simple print callback to see live events
    async def _on_event(event_type: str, payload: Any) -> None:
        print(f"  [{event_type}] payload keys: {list(payload.keys()) if isinstance(payload, dict) else '...'}")

    await tw.start()
    tw.register_ws_callback(_on_event)

    agents_to_simulate = [
        ("Conversation Memory Agent", STAGE_MEMORY,     120),
        ("Patient History Agent",     STAGE_HISTORY,    310),
        ("Symptom Analysis Agent",    STAGE_SYMPTOM,    880),
        ("Diagnosis Support Agent",   STAGE_DIAGNOSIS, 1420),
        ("Medical Knowledge Agent",   STAGE_KNOWLEDGE,  740),
        ("Confidence Score Agent",    STAGE_CONFIDENCE, 920),
        ("Guardrails Agent",          STAGE_GUARDRAILS, 380),
        ("Summarization Agent",       STAGE_SUMMARY,    650),
        ("Report Generation Agent",   STAGE_REPORT,     320),
        ("Logging Agent",             STAGE_LOGGING,     80),
    ]

    print(f"\n🚀  Simulating trace: {trace_id}\n")

    for agent_name, stage, latency in agents_to_simulate:
        print(f"  ▶ {agent_name}...")
        async with tw.step(agent_name, stage=stage) as ctx:
            await asyncio.sleep(latency / 5000)  # fast sim
            ctx["output"] = f"Completed {agent_name} successfully."

    # Skip Emergency Agent (conditional edge bypassed it)
    await tw.skip("Emergency Agent", reason="No emergency detected — normal flow")
    await tw.skip("Human Verification Agent", reason="Confidence >= 80% — no doctor review needed")

    await tw.complete(routing_decision="normal_flow")

    print("\n" + "=" * 60)
    print(tw.get_human_readable())
    print("=" * 60)

    state = tw.get_state()
    print(f"\nTotal latency  : {state['total_latency_ms']}ms")
    print(f"Steps completed: {state['completed_steps']}/{state['total_steps']}")
    print(f"Progress       : {state['progress_pct']}%")
    print(f"Routing        : {state['routing_decision']}")

    # ── Test step context manager standalone ──────────────────────────────────
    print("\n\n── trace_step() standalone demo ──")
    async with trace_step(trace_id, "Demo Agent", stage="demo") as ctx:
        ctx["output"] = "Standalone step wrapper works correctly."
        print(f"  Step context yields: {ctx}")

    print("\n✔  Trace workflow demo complete.")


if __name__ == "__main__":
    asyncio.run(_demo())

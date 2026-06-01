"""
MediGraph AI — Trace Manager
==============================
Core observability layer for all LangGraph workflow executions.

Responsibilities
----------------
- Generate and manage trace IDs for every workflow session
- Track real-time agent execution status (running / done / failed / skipped)
- Maintain an ordered execution log per session
- Compute timing and latency for each agent step
- Broadcast trace updates over WebSocket to the frontend
- Persist all trace data to SQLite via db_manager
- Provide a human-readable trace summary for the Doctor Approval panel

Trace ID format
---------------
  Medical  : TRC-MED-{session_suffix}-{hex8}   e.g. TRC-MED-1091-A3F2C8D1
  Insurance: TRC-INS-{claim_suffix}-{hex8}     e.g. TRC-INS-0241-B7E1A2F4

Step status values
------------------
  running   — agent has started, not yet complete
  done      — agent completed successfully
  failed    — agent raised an exception
  skipped   — agent was bypassed by a conditional edge
  waiting   — workflow paused for human input

Usage
-----
    from backend.tracing.trace_manager import trace_manager

    # start tracing a new workflow
    trace_id = trace_manager.create_trace(
        session_id="CH_1091",
        workflow_type="medical_general",
        patient_id="PAT_00291",
    )

    # record each agent step
    trace_manager.start_step(trace_id, "Symptom Analysis Agent")
    # ... agent runs ...
    trace_manager.complete_step(trace_id, "Symptom Analysis Agent", latency_ms=880)

    # get the current state for the frontend
    state = trace_manager.get_trace_state(trace_id)

    # persist to DB
    await trace_manager.persist(trace_id)
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

log = logging.getLogger("medigraph.trace_manager")

# ── step status constants ─────────────────────────────────────────────────────
STATUS_RUNNING = "running"
STATUS_DONE    = "done"
STATUS_FAILED  = "failed"
STATUS_SKIPPED = "skipped"
STATUS_WAITING = "waiting"
STATUS_PENDING = "pending"


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TraceStep:
    """One agent execution step within a workflow trace."""
    agent_name:   str
    node_name:    str                          # LangGraph node identifier
    status:       str = STATUS_PENDING
    stage:        str = ""                     # e.g. "diagnosis", "ocr", "fraud_detection"
    llm_provider: Optional[str] = None        # groq | cohere | none
    input_summary:  Optional[str] = None
    output_summary: Optional[str] = None
    error_message:  Optional[str] = None
    latency_ms:     Optional[int] = None
    token_usage:    Optional[int] = None
    started_at:     Optional[datetime] = None
    completed_at:   Optional[datetime] = None
    _start_mono:    float = field(default=0.0, repr=False)

    def start(self) -> None:
        self.status = STATUS_RUNNING
        self.started_at = datetime.utcnow()
        self._start_mono = time.monotonic()

    def complete(
        self,
        output_summary: Optional[str] = None,
        token_usage: Optional[int] = None,
        latency_ms: Optional[int] = None,
    ) -> None:
        self.status = STATUS_DONE
        self.completed_at = datetime.utcnow()
        if output_summary:
            self.output_summary = output_summary[:500]  # truncate for storage
        if token_usage:
            self.token_usage = token_usage
        if latency_ms is not None:
            self.latency_ms = latency_ms
        elif self._start_mono:
            self.latency_ms = int((time.monotonic() - self._start_mono) * 1000)

    def fail(self, error: str) -> None:
        self.status = STATUS_FAILED
        self.completed_at = datetime.utcnow()
        self.error_message = error[:300]
        if self._start_mono:
            self.latency_ms = int((time.monotonic() - self._start_mono) * 1000)

    def skip(self, reason: str = "") -> None:
        self.status = STATUS_SKIPPED
        self.completed_at = datetime.utcnow()
        if reason:
            self.output_summary = f"Skipped: {reason}"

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
        """Compact dict for WebSocket broadcast to frontend trace panel."""
        return {
            "agent":      self.agent_name,
            "status":     self.status,
            "stage":      self.stage,
            "latency_ms": self.latency_ms,
            "ts":         (self.completed_at or self.started_at or datetime.utcnow()).isoformat(),
        }


@dataclass
class WorkflowTrace:
    """Complete trace for one workflow session."""
    trace_id:       str
    session_id:     str
    workflow_type:  str
    patient_id:     str

    overall_status:   str = STATUS_RUNNING
    workflow_stage:   str = "initializing"
    current_agent:    Optional[str] = None
    routing_decision: Optional[str] = None

    steps:          list[TraceStep] = field(default_factory=list)
    _step_index:    dict[str, int]  = field(default_factory=dict, repr=False)

    started_at:    datetime = field(default_factory=datetime.utcnow)
    updated_at:    datetime = field(default_factory=datetime.utcnow)
    completed_at:  Optional[datetime] = None

    # callbacks registered by routes/ws to push live updates
    _callbacks: list[Callable] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── step management ───────────────────────────────────────────────────────

    def add_step(
        self,
        agent_name: str,
        node_name: str = "",
        stage: str = "",
        llm_provider: Optional[str] = None,
        input_summary: Optional[str] = None,
    ) -> TraceStep:
        """Register a new step (does NOT start it yet)."""
        step = TraceStep(
            agent_name=agent_name,
            node_name=node_name or agent_name.lower().replace(" ", "_"),
            stage=stage,
            llm_provider=llm_provider,
            input_summary=input_summary[:300] if input_summary else None,
        )
        with self._lock:
            self._step_index[agent_name] = len(self.steps)
            self.steps.append(step)
        return step

    def get_step(self, agent_name: str) -> Optional[TraceStep]:
        with self._lock:
            idx = self._step_index.get(agent_name)
            if idx is not None:
                return self.steps[idx]
        return None

    def start_step(self, agent_name: str) -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.start()
            with self._lock:
                self.current_agent = agent_name
                self.updated_at = datetime.utcnow()
        return step

    def complete_step(
        self,
        agent_name: str,
        output_summary: Optional[str] = None,
        token_usage: Optional[int] = None,
        latency_ms: Optional[int] = None,
    ) -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.complete(
                output_summary=output_summary,
                token_usage=token_usage,
                latency_ms=latency_ms,
            )
            with self._lock:
                self.updated_at = datetime.utcnow()
        return step

    def fail_step(self, agent_name: str, error: str) -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.fail(error)
            with self._lock:
                self.updated_at = datetime.utcnow()
        return step

    def skip_step(self, agent_name: str, reason: str = "") -> Optional[TraceStep]:
        step = self.get_step(agent_name)
        if step:
            step.skip(reason)
            with self._lock:
                self.updated_at = datetime.utcnow()
        return step

    # ── overall status ────────────────────────────────────────────────────────

    def set_stage(self, stage: str) -> None:
        with self._lock:
            self.workflow_stage = stage
            self.updated_at = datetime.utcnow()

    def set_routing_decision(self, decision: str) -> None:
        with self._lock:
            self.routing_decision = decision
            self.updated_at = datetime.utcnow()

    def pause_for_human(self) -> None:
        with self._lock:
            self.overall_status = STATUS_WAITING
            self.updated_at = datetime.utcnow()

    def complete_trace(self, routing_decision: Optional[str] = None) -> None:
        with self._lock:
            self.overall_status = STATUS_DONE
            self.completed_at = datetime.utcnow()
            self.updated_at = datetime.utcnow()
            if routing_decision:
                self.routing_decision = routing_decision

    def fail_trace(self) -> None:
        with self._lock:
            self.overall_status = STATUS_FAILED
            self.completed_at = datetime.utcnow()
            self.updated_at = datetime.utcnow()

    # ── computed properties ───────────────────────────────────────────────────

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def completed_steps(self) -> int:
        return sum(
            1 for s in self.steps
            if s.status in (STATUS_DONE, STATUS_SKIPPED)
        )

    @property
    def failed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == STATUS_FAILED)

    @property
    def total_latency_ms(self) -> int:
        return sum(s.latency_ms or 0 for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return sum(s.token_usage or 0 for s in self.steps)

    # ── serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id":        self.trace_id,
            "session_id":      self.session_id,
            "workflow_type":   self.workflow_type,
            "patient_id":      self.patient_id,
            "overall_status":  self.overall_status,
            "workflow_stage":  self.workflow_stage,
            "current_agent":   self.current_agent,
            "routing_decision":self.routing_decision,
            "total_steps":     self.total_steps,
            "completed_steps": self.completed_steps,
            "failed_steps":    self.failed_steps,
            "total_latency_ms":self.total_latency_ms,
            "total_tokens":    self.total_tokens,
            "started_at":      self.started_at.isoformat(),
            "updated_at":      self.updated_at.isoformat(),
            "completed_at":    self.completed_at.isoformat() if self.completed_at else None,
            "steps":           [s.to_dict() for s in self.steps],
        }

    def to_frontend_state(self) -> dict[str, Any]:
        """Compact state dict for WebSocket broadcast."""
        return {
            "trace_id":        self.trace_id,
            "session_id":      self.session_id,
            "overall_status":  self.overall_status,
            "workflow_stage":  self.workflow_stage,
            "current_agent":   self.current_agent,
            "routing_decision":self.routing_decision,
            "completed_steps": self.completed_steps,
            "total_steps":     self.total_steps,
            "updated_at":      self.updated_at.isoformat(),
            "steps":           [s.to_frontend_dict() for s in self.steps],
        }

    def to_human_readable(self) -> str:
        """
        Build the [✔] / [⏳] / [✗] status block shown in the
        Doctor Approval panel and Workflow Trace view.
        """
        icons = {
            STATUS_DONE:    "✔",
            STATUS_FAILED:  "✗",
            STATUS_SKIPPED: "↷",
            STATUS_RUNNING: "⏳",
            STATUS_WAITING: "⏸",
            STATUS_PENDING: "○",
        }
        lines = [
            f"Trace ID : {self.trace_id}",
            f"Workflow : {self.workflow_type}",
            f"Stage    : {self.workflow_stage}",
            f"Status   : {self.overall_status.upper()}",
            f"Progress : {self.completed_steps}/{self.total_steps} agents",
            f"Latency  : {self.total_latency_ms}ms total",
            "",
            "Agent Execution Log:",
        ]
        for step in self.steps:
            icon = icons.get(step.status, "?")
            lat = f" ({step.latency_ms}ms)" if step.latency_ms else ""
            err = f" — ERROR: {step.error_message}" if step.error_message else ""
            lines.append(f"  [{icon}] {step.agent_name}{lat}{err}")

        if self.routing_decision:
            lines.append(f"\nRouting Decision: {self.routing_decision}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"<WorkflowTrace {self.trace_id} "
            f"[{self.workflow_type}] "
            f"{self.completed_steps}/{self.total_steps} "
            f"status={self.overall_status}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  TRACE MANAGER  (singleton)
# ══════════════════════════════════════════════════════════════════════════════

class TraceManager:
    """
    Process-wide registry of all active WorkflowTrace objects.

    Provides:
    - trace creation with unique ID generation
    - step lifecycle management (start / complete / fail / skip)
    - DB persistence via db_manager
    - Callback registration for WebSocket live push
    """

    def __init__(self) -> None:
        self._traces: dict[str, WorkflowTrace] = {}
        self._lock = threading.Lock()

    # ── trace creation ────────────────────────────────────────────────────────

    def create_trace(
        self,
        session_id: str,
        workflow_type: str,
        patient_id: str,
    ) -> str:
        """
        Create a new WorkflowTrace and return its trace_id.

        Trace ID format:
          TRC-MED-{session_suffix}-{hex8}   (medical workflows)
          TRC-INS-{session_suffix}-{hex8}   (insurance workflows)
        """
        prefix = "INS" if "insurance" in workflow_type else "MED"
        suffix = session_id.split("_")[-1] if "_" in session_id else session_id
        hex_part = uuid.uuid4().hex[:8].upper()
        trace_id = f"TRC-{prefix}-{suffix}-{hex_part}"

        trace = WorkflowTrace(
            trace_id=trace_id,
            session_id=session_id,
            workflow_type=workflow_type,
            patient_id=patient_id,
        )

        with self._lock:
            self._traces[trace_id] = trace

        log.info(
            "Created trace %s for session=%s type=%s",
            trace_id, session_id, workflow_type,
        )
        return trace_id

    def get_trace(self, trace_id: str) -> Optional[WorkflowTrace]:
        """Return the WorkflowTrace for a given trace_id, or None."""
        return self._traces.get(trace_id)

    def get_trace_by_session(self, session_id: str) -> Optional[WorkflowTrace]:
        """Find the active trace for a session_id."""
        with self._lock:
            for trace in self._traces.values():
                if trace.session_id == session_id:
                    return trace
        return None

    # ── step lifecycle ────────────────────────────────────────────────────────

    def register_step(
        self,
        trace_id: str,
        agent_name: str,
        node_name: str = "",
        stage: str = "",
        llm_provider: Optional[str] = None,
        input_summary: Optional[str] = None,
    ) -> Optional[TraceStep]:
        """
        Register a new step in the trace (status = pending).
        Call this at workflow definition time to pre-populate the trace.
        """
        trace = self.get_trace(trace_id)
        if not trace:
            log.warning("register_step: trace %s not found", trace_id)
            return None
        return trace.add_step(
            agent_name=agent_name,
            node_name=node_name,
            stage=stage,
            llm_provider=llm_provider,
            input_summary=input_summary,
        )

    def start_step(
        self,
        trace_id: str,
        agent_name: str,
        stage: Optional[str] = None,
    ) -> Optional[TraceStep]:
        """Mark a step as running and fire callbacks."""
        trace = self.get_trace(trace_id)
        if not trace:
            return None

        # auto-register if not already registered
        if not trace.get_step(agent_name):
            trace.add_step(agent_name=agent_name, stage=stage or "")

        step = trace.start_step(agent_name)
        if stage:
            trace.set_stage(stage)

        self._fire_callbacks(trace_id, "step_started", step)
        return step

    def complete_step(
        self,
        trace_id: str,
        agent_name: str,
        output_summary: Optional[str] = None,
        token_usage: Optional[int] = None,
        latency_ms: Optional[int] = None,
    ) -> Optional[TraceStep]:
        """Mark a step as done and fire callbacks."""
        trace = self.get_trace(trace_id)
        if not trace:
            return None
        step = trace.complete_step(
            agent_name=agent_name,
            output_summary=output_summary,
            token_usage=token_usage,
            latency_ms=latency_ms,
        )
        self._fire_callbacks(trace_id, "step_completed", step)
        return step

    def fail_step(
        self,
        trace_id: str,
        agent_name: str,
        error: str,
    ) -> Optional[TraceStep]:
        """Mark a step as failed and fire callbacks."""
        trace = self.get_trace(trace_id)
        if not trace:
            return None
        step = trace.fail_step(agent_name, error)
        self._fire_callbacks(trace_id, "step_failed", step)
        log.error("Trace %s — step '%s' failed: %s", trace_id, agent_name, error)
        return step

    def skip_step(
        self,
        trace_id: str,
        agent_name: str,
        reason: str = "",
    ) -> Optional[TraceStep]:
        """Mark a step as skipped (conditional edge bypassed it)."""
        trace = self.get_trace(trace_id)
        if not trace:
            return None
        step = trace.skip_step(agent_name, reason)
        self._fire_callbacks(trace_id, "step_skipped", step)
        return step

    # ── overall trace state ───────────────────────────────────────────────────

    def set_stage(self, trace_id: str, stage: str) -> None:
        trace = self.get_trace(trace_id)
        if trace:
            trace.set_stage(stage)
            self._fire_callbacks(trace_id, "stage_changed", stage)

    def set_routing_decision(self, trace_id: str, decision: str) -> None:
        trace = self.get_trace(trace_id)
        if trace:
            trace.set_routing_decision(decision)
            self._fire_callbacks(trace_id, "routing_decision", decision)

    def pause_for_human(self, trace_id: str) -> None:
        trace = self.get_trace(trace_id)
        if trace:
            trace.pause_for_human()
            self._fire_callbacks(trace_id, "paused_human", None)
            log.info("Trace %s paused for human verification", trace_id)

    def complete_trace(
        self, trace_id: str, routing_decision: Optional[str] = None
    ) -> None:
        trace = self.get_trace(trace_id)
        if trace:
            trace.complete_trace(routing_decision)
            self._fire_callbacks(trace_id, "trace_completed", routing_decision)
            log.info("Trace %s completed (routing=%s)", trace_id, routing_decision)

    def fail_trace(self, trace_id: str) -> None:
        trace = self.get_trace(trace_id)
        if trace:
            trace.fail_trace()
            self._fire_callbacks(trace_id, "trace_failed", None)
            log.error("Trace %s failed", trace_id)

    # ── read helpers ──────────────────────────────────────────────────────────

    def get_trace_state(self, trace_id: str) -> Optional[dict[str, Any]]:
        trace = self.get_trace(trace_id)
        return trace.to_dict() if trace else None

    def get_frontend_state(self, trace_id: str) -> Optional[dict[str, Any]]:
        trace = self.get_trace(trace_id)
        return trace.to_frontend_state() if trace else None

    def get_human_readable(self, trace_id: str) -> str:
        trace = self.get_trace(trace_id)
        return trace.to_human_readable() if trace else f"Trace {trace_id} not found."

    # ── db persistence ────────────────────────────────────────────────────────

    async def persist(self, trace_id: str) -> None:
        """
        Persist the current trace state to SQLite via db_manager.
        Called after each significant step and at workflow completion.
        """
        trace = self.get_trace(trace_id)
        if not trace:
            return

        from backend.database.db_manager import db
        import json

        steps_json = json.dumps([s.to_dict() for s in trace.steps])

        try:
            await db.update_trace_status(
                trace_id=trace_id,
                overall_status=trace.overall_status,
                workflow_stage=trace.workflow_stage,
                routing_decision=trace.routing_decision,
            )
            # also write steps_json directly
            async with db.session() as s:
                from sqlalchemy import update
                from backend.database.models import TraceStatus
                await s.execute(
                    update(TraceStatus)
                    .where(TraceStatus.trace_id == trace_id)
                    .values(
                        steps_json=steps_json,
                        current_agent=trace.current_agent,
                    )
                )
        except Exception as exc:
            log.warning("Failed to persist trace %s: %s", trace_id, exc)

    # ── callbacks (WebSocket live push) ──────────────────────────────────────

    def register_callback(
        self,
        trace_id: str,
        callback: Callable[[str, Any], None],
    ) -> None:
        """
        Register a callback to be fired on every trace event.
        Used by the WebSocket handler to push live updates.

        callback signature: callback(event_type: str, payload: Any)
        """
        trace = self.get_trace(trace_id)
        if trace:
            trace._callbacks.append(callback)

    def _fire_callbacks(
        self, trace_id: str, event_type: str, payload: Any
    ) -> None:
        trace = self.get_trace(trace_id)
        if not trace:
            return
        for cb in list(trace._callbacks):
            try:
                if asyncio.iscoroutinefunction(cb):
                    # schedule async callback on the running event loop
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        loop.create_task(cb(event_type, payload))
                else:
                    cb(event_type, payload)
            except Exception as exc:
                log.warning("Trace callback error: %s", exc)

    # ── cleanup ───────────────────────────────────────────────────────────────

    def destroy(self, trace_id: str) -> None:
        """Remove a completed trace from memory."""
        with self._lock:
            self._traces.pop(trace_id, None)

    def active_trace_ids(self) -> list[str]:
        with self._lock:
            return list(self._traces.keys())

    def __len__(self) -> int:
        return len(self._traces)

    def __repr__(self) -> str:
        return f"<TraceManager active_traces={len(self._traces)}>"


# ── Module-level singleton ─────────────────────────────────────────────────────
trace_manager = TraceManager()

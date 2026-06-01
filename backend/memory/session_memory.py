"""
MediGraph AI — Session Memory
==============================
Manages the in-process, short-lived memory for a single workflow session.

Responsibilities
----------------
- Store and retrieve the active workflow state for a session
- Hold references to uploaded documents for the current session
- Track the active diagnosis context (symptoms, provisional diagnosis, confidence)
- Track the active insurance claim context
- Provide the last-N messages for LLM context windows
- Support message-to-message context resolution
  (e.g. "It got worse" → "it" refers to the fever mentioned 2 turns ago)

Design
------
SessionMemory is a pure in-memory store keyed by session_id.
It is NOT persisted — that is the job of persistent_memory.py and the DB.
One SessionMemory object lives for the duration of one workflow execution and
is discarded when the session completes or the worker process restarts.

The global SessionMemoryStore holds all active sessions and is imported as a
singleton by agents and routes.

Usage
-----
    from backend.memory.session_memory import session_store

    # inside a workflow node / agent
    mem = session_store.get_or_create(session_id)
    mem.add_message("user", "I have fever")
    mem.set_diagnosis_context(symptoms=["fever", "chills"], provisional="Viral Fever")
    recent = mem.get_recent_messages(n=6)
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


# ══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SessionMessage:
    """A single conversation turn stored in session memory."""
    role: str                          # "user" | "assistant" | "system" | agent name
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    agent_name: Optional[str] = None   # which agent produced this (if assistant)
    token_count: Optional[int] = None


@dataclass
class DiagnosisContext:
    """
    Holds the evolving medical context for the current session.
    Updated by the Symptom Analysis Agent and Diagnosis Support Agent.
    """
    symptoms: list[str] = field(default_factory=list)
    severity: Optional[str] = None            # mild | moderate | severe | critical
    onset: Optional[str] = None               # "2 days ago", "since yesterday"
    provisional_diagnosis: Optional[str] = None
    differential_diagnoses: list[str] = field(default_factory=list)
    emergency_detected: bool = False
    groq_confidence: Optional[float] = None
    cohere_confidence: Optional[float] = None
    final_confidence: Optional[float] = None
    routing_decision: Optional[str] = None    # normal_flow | emergency | doctor_review
    last_updated: datetime = field(default_factory=datetime.utcnow)

    def update_confidence(
        self,
        groq: Optional[float] = None,
        cohere: Optional[float] = None,
    ) -> None:
        if groq is not None:
            self.groq_confidence = groq
        if cohere is not None:
            self.cohere_confidence = cohere
        if self.groq_confidence and self.cohere_confidence:
            self.final_confidence = round(
                (self.groq_confidence + self.cohere_confidence) / 2, 1
            )
        self.last_updated = datetime.utcnow()


@dataclass
class ClaimContext:
    """
    Holds the evolving insurance claim context for the current session.
    Updated by the Claims Parser Agent and Claims Validation Agent.
    """
    claim_type: Optional[str] = None          # Hospitalization | Pharmacy | …
    description: Optional[str] = None
    amount: Optional[float] = None
    hospital_name: Optional[str] = None
    policy_clauses_checked: list[str] = field(default_factory=list)
    fraud_score: Optional[float] = None       # 0.0–1.0
    fraud_risk: Optional[str] = None          # Low | Medium | High | Very High
    groq_relevancy: Optional[float] = None
    cohere_relevancy: Optional[float] = None
    final_relevancy: Optional[float] = None
    validation_status: Optional[str] = None   # valid | invalid | pending
    routing_decision: Optional[str] = None    # auto_approve | manual_review | reject
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class DocumentReference:
    """Lightweight reference to a document uploaded in this session."""
    doc_db_id: int
    original_filename: str
    doc_type: str              # prescription | lab_report | bill | …
    ocr_status: str            # pending | processing | completed | failed
    stored_path: str
    extracted_text: Optional[str] = None
    extracted_entities: Optional[dict] = None
    uploaded_at: datetime = field(default_factory=datetime.utcnow)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION MEMORY
# ══════════════════════════════════════════════════════════════════════════════

class SessionMemory:
    """
    In-memory state for one active workflow session.

    Thread-safe via a per-instance lock.  All mutating methods acquire the lock.
    """

    def __init__(self, session_id: str, workflow_type: str, patient_id: str) -> None:
        self.session_id = session_id
        self.workflow_type = workflow_type
        self.patient_id = patient_id
        self.created_at = datetime.utcnow()

        self._lock = threading.Lock()
        self._messages: list[SessionMessage] = []
        self._documents: list[DocumentReference] = []
        self._diagnosis: DiagnosisContext = DiagnosisContext()
        self._claim: ClaimContext = ClaimContext()
        self._metadata: dict[str, Any] = {}  # arbitrary key-value store for agents

    # ── messages ──────────────────────────────────────────────────────────────

    def add_message(
        self,
        role: str,
        content: str,
        agent_name: Optional[str] = None,
        token_count: Optional[int] = None,
    ) -> SessionMessage:
        """Append a new message to the session history."""
        msg = SessionMessage(
            role=role,
            content=content,
            agent_name=agent_name,
            token_count=token_count,
        )
        with self._lock:
            self._messages.append(msg)
        return msg

    def get_all_messages(self) -> list[SessionMessage]:
        """Return a copy of the full message list."""
        with self._lock:
            return list(self._messages)

    def get_recent_messages(self, n: int = 10) -> list[SessionMessage]:
        """Return the last n messages (chronological order)."""
        with self._lock:
            return list(self._messages[-n:])

    def get_context_window(self, n: int = 10) -> list[dict[str, str]]:
        """
        Return the last n messages formatted as
        [{"role": "user"|"assistant", "content": "..."}]
        suitable for passing directly to an LLM.
        """
        msgs = self.get_recent_messages(n)
        result = []
        for m in msgs:
            llm_role = "assistant" if m.role not in ("user", "system") else m.role
            result.append({"role": llm_role, "content": m.content})
        return result

    def message_count(self) -> int:
        with self._lock:
            return len(self._messages)

    # ── message-to-message context resolution ────────────────────────────────

    def resolve_pronoun_context(self, text: str) -> str:
        """
        Attempt to resolve ambiguous pronouns / references in the user's latest
        message by looking at the recent conversation.

        Examples
        --------
        "It got worse today"  →  "The fever got worse today"
        "That medicine"       →  "Metformin" (if last bot message mentioned it)

        This is a lightweight heuristic pass.  The LLM itself handles the bulk
        of the resolution once the enriched context window is sent to it.

        Returns the original text with a prepended context note when a likely
        reference is found, so the downstream LLM can reason correctly.
        """
        recent = self.get_recent_messages(n=6)
        if not recent:
            return text

        lower = text.lower()
        pronouns = {"it", "this", "that", "these", "they", "them"}
        words = set(lower.split())

        if not (words & pronouns):
            return text  # no ambiguous pronoun — return as-is

        # gather nouns from last few turns as candidate referents
        candidate_subjects = []
        for msg in reversed(recent[:-1]):  # exclude the latest message itself
            content_lower = msg.content.lower()
            # simple heuristic: pick the first medical-sounding noun-phrase
            # A real implementation would use spaCy NER or the LLM itself
            if any(kw in content_lower for kw in (
                "fever", "pain", "cough", "headache", "swelling", "rash",
                "nausea", "vomiting", "dizziness", "prescription", "medicine",
                "blood", "sugar", "pressure", "infection",
            )):
                # extract the first matching keyword as a candidate
                for kw in (
                    "fever", "pain", "cough", "headache", "swelling", "rash",
                    "nausea", "vomiting", "dizziness", "blood pressure",
                    "blood sugar", "infection",
                ):
                    if kw in content_lower:
                        candidate_subjects.append(kw)
                        break
                if candidate_subjects:
                    break

        if not candidate_subjects:
            return text

        referent = candidate_subjects[0]
        context_note = f"[Context: '{referent}' was discussed earlier] "
        return context_note + text

    # ── diagnosis context ─────────────────────────────────────────────────────

    def set_diagnosis_context(
        self,
        symptoms: Optional[list[str]] = None,
        severity: Optional[str] = None,
        onset: Optional[str] = None,
        provisional_diagnosis: Optional[str] = None,
        differential_diagnoses: Optional[list[str]] = None,
        emergency_detected: Optional[bool] = None,
        routing_decision: Optional[str] = None,
    ) -> None:
        """Update the diagnosis context for this session."""
        with self._lock:
            d = self._diagnosis
            if symptoms is not None:
                # merge, dedup
                d.symptoms = list(dict.fromkeys(d.symptoms + symptoms))
            if severity is not None:
                d.severity = severity
            if onset is not None:
                d.onset = onset
            if provisional_diagnosis is not None:
                d.provisional_diagnosis = provisional_diagnosis
            if differential_diagnoses is not None:
                d.differential_diagnoses = differential_diagnoses
            if emergency_detected is not None:
                d.emergency_detected = emergency_detected
            if routing_decision is not None:
                d.routing_decision = routing_decision
            d.last_updated = datetime.utcnow()

    def update_confidence(
        self,
        groq: Optional[float] = None,
        cohere: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._diagnosis.update_confidence(groq=groq, cohere=cohere)

    def get_diagnosis_context(self) -> DiagnosisContext:
        with self._lock:
            return self._diagnosis

    # ── claim context ─────────────────────────────────────────────────────────

    def set_claim_context(self, **kwargs: Any) -> None:
        """Update any fields on the ClaimContext."""
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self._claim, k):
                    setattr(self._claim, k, v)
            self._claim.last_updated = datetime.utcnow()

    def get_claim_context(self) -> ClaimContext:
        with self._lock:
            return self._claim

    # ── documents ─────────────────────────────────────────────────────────────

    def add_document(
        self,
        doc_db_id: int,
        original_filename: str,
        doc_type: str,
        ocr_status: str,
        stored_path: str,
        extracted_text: Optional[str] = None,
        extracted_entities: Optional[dict] = None,
    ) -> DocumentReference:
        ref = DocumentReference(
            doc_db_id=doc_db_id,
            original_filename=original_filename,
            doc_type=doc_type,
            ocr_status=ocr_status,
            stored_path=stored_path,
            extracted_text=extracted_text,
            extracted_entities=extracted_entities,
        )
        with self._lock:
            self._documents.append(ref)
        return ref

    def get_documents(self) -> list[DocumentReference]:
        with self._lock:
            return list(self._documents)

    def get_document_by_id(self, doc_db_id: int) -> Optional[DocumentReference]:
        with self._lock:
            for d in self._documents:
                if d.doc_db_id == doc_db_id:
                    return d
        return None

    def update_document_ocr(
        self,
        doc_db_id: int,
        ocr_status: str,
        extracted_text: Optional[str] = None,
        extracted_entities: Optional[dict] = None,
    ) -> None:
        with self._lock:
            for d in self._documents:
                if d.doc_db_id == doc_db_id:
                    d.ocr_status = ocr_status
                    if extracted_text is not None:
                        d.extracted_text = extracted_text
                    if extracted_entities is not None:
                        d.extracted_entities = extracted_entities
                    break

    # ── arbitrary metadata ────────────────────────────────────────────────────

    def set(self, key: str, value: Any) -> None:
        """Store an arbitrary value under a string key."""
        with self._lock:
            self._metadata[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._metadata.get(key, default)

    # ── summary snapshot ──────────────────────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        """
        Return a JSON-serialisable snapshot of the current session state.
        Used by the Trace Agent and Summarization Agent.
        """
        with self._lock:
            diag = self._diagnosis
            claim = self._claim
            return {
                "session_id": self.session_id,
                "workflow_type": self.workflow_type,
                "patient_id": self.patient_id,
                "message_count": len(self._messages),
                "document_count": len(self._documents),
                "diagnosis": {
                    "symptoms": diag.symptoms,
                    "severity": diag.severity,
                    "provisional_diagnosis": diag.provisional_diagnosis,
                    "differential_diagnoses": diag.differential_diagnoses,
                    "emergency_detected": diag.emergency_detected,
                    "groq_confidence": diag.groq_confidence,
                    "cohere_confidence": diag.cohere_confidence,
                    "final_confidence": diag.final_confidence,
                    "routing_decision": diag.routing_decision,
                },
                "claim": {
                    "claim_type": claim.claim_type,
                    "amount": claim.amount,
                    "fraud_score": claim.fraud_score,
                    "fraud_risk": claim.fraud_risk,
                    "final_relevancy": claim.final_relevancy,
                    "routing_decision": claim.routing_decision,
                },
                "created_at": self.created_at.isoformat(),
            }

    def __repr__(self) -> str:
        return (
            f"<SessionMemory {self.session_id} "
            f"[{self.workflow_type}] msgs={self.message_count()}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION MEMORY STORE  (module-level singleton)
# ══════════════════════════════════════════════════════════════════════════════

class SessionMemoryStore:
    """
    Process-wide registry of active SessionMemory objects.

    Usage
    -----
        from backend.memory.session_memory import session_store

        mem = session_store.get_or_create(
            session_id="CH_1091",
            workflow_type="medical_general",
            patient_id="PAT_00291",
        )

        # later, in another agent in the same process:
        mem = session_store.get("CH_1091")
    """

    def __init__(self) -> None:
        self._store: dict[str, SessionMemory] = {}
        self._lock = threading.Lock()

    def get_or_create(
        self,
        session_id: str,
        workflow_type: str = "medical_general",
        patient_id: str = "",
    ) -> SessionMemory:
        """Return an existing session memory or create one."""
        with self._lock:
            if session_id not in self._store:
                self._store[session_id] = SessionMemory(
                    session_id=session_id,
                    workflow_type=workflow_type,
                    patient_id=patient_id,
                )
        return self._store[session_id]

    def get(self, session_id: str) -> Optional[SessionMemory]:
        """Return existing session memory or None."""
        return self._store.get(session_id)

    def destroy(self, session_id: str) -> None:
        """Remove a session from memory (call when session completes)."""
        with self._lock:
            self._store.pop(session_id, None)

    def active_sessions(self) -> list[str]:
        """Return all session IDs currently in memory."""
        with self._lock:
            return list(self._store.keys())

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"<SessionMemoryStore active={len(self._store)}>"


# ── Singleton ─────────────────────────────────────────────────────────────────
session_store = SessionMemoryStore()

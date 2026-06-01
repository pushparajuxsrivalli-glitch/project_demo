"""
MediGraph AI — Conversation Context
=====================================
The single entry point that ties all three memory layers together for agents.

Memory layers
-------------
  1. SessionMemory      — in-process, current workflow state, message history
  2. SemanticMemory     — ChromaDB embeddings, similar past interactions
  3. PersistentMemory   — SQLite, full patient record, write-back

This module provides ConversationContext — one object per session that
agents interact with instead of touching three separate modules.

Responsibilities
----------------
- Build the complete LLM context for each agent turn:
    * system prompt memory block (patient data from PersistentMemory)
    * recent message history (from SessionMemory)
    * semantically similar past interactions (from SemanticMemory)
- Handle message-to-message context resolution (pronoun / reference linking)
- Provide a single write method that persists to all layers simultaneously
- Supply the Conversation Memory Agent with its full working context

Usage
-----
    from backend.memory.conversation_context import ConversationContext

    # at workflow start
    ctx = ConversationContext(
        session_id="CH_1091",
        patient_id="PAT_00291",
        workflow_type="medical_general",
    )
    await ctx.initialize()

    # add a user message (writes to all layers)
    await ctx.add_user_message("I have been feeling feverish")

    # get the full LLM-ready context for an agent
    llm_context = await ctx.build_agent_context(
        agent_name="Symptom Analysis Agent",
        current_input="fever and chills",
    )

    # add an assistant response
    await ctx.add_assistant_message(
        content="Based on your symptoms...",
        agent_name="Diagnosis Support Agent",
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from backend.memory.session_memory import SessionMemory, session_store
from backend.memory.semantic_memory import semantic_mem
from backend.memory.persistent_memory import persistent_mem

log = logging.getLogger("medigraph.conversation_context")


# ══════════════════════════════════════════════════════════════════════════════
#  AGENT CONTEXT  (what gets passed to every LLM call)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AgentContext:
    """
    Fully assembled context package passed to an agent's LLM call.

    Fields
    ------
    system_prompt_memory : str
        Patient memory block formatted for the system prompt.
    recent_messages : list[dict]
        Last N messages as [{"role": ..., "content": ...}] for the LLM.
    semantic_context : str
        Relevant past interactions retrieved from ChromaDB.
    resolved_input : str
        The user's current input after pronoun/reference resolution.
    patient_context : dict
        Raw patient context dict for agent logic (allergy checks, etc.)
    session_snapshot : dict
        Current session state snapshot.
    """
    system_prompt_memory: str = ""
    recent_messages: list[dict] = field(default_factory=list)
    semantic_context: str = ""
    resolved_input: str = ""
    patient_context: dict = field(default_factory=dict)
    session_snapshot: dict = field(default_factory=dict)

    def to_system_prompt(self, agent_system_prompt: str = "") -> str:
        """
        Combine the agent's own system prompt with the memory block and
        semantic context into one final system prompt string.

        Usage in an agent
        -----------------
            system = ctx.to_system_prompt(SYMPTOM_ANALYSIS_SYSTEM_PROMPT)
            response = groq_client.chat(system=system, messages=ctx.recent_messages)
        """
        parts: list[str] = []

        if agent_system_prompt:
            parts.append(agent_system_prompt)

        if self.system_prompt_memory:
            parts.append(self.system_prompt_memory)

        if self.semantic_context:
            parts.append(
                "=== RELEVANT PAST INTERACTIONS ===\n"
                + self.semantic_context
                + "\n=================================="
            )

        return "\n\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERSATION CONTEXT
# ══════════════════════════════════════════════════════════════════════════════

class ConversationContext:
    """
    Unified memory interface for one workflow session.

    Lifecycle
    ---------
    1. Instantiate at workflow start.
    2. Call await ctx.initialize() to load patient data.
    3. Use ctx.add_user_message() / ctx.add_assistant_message() for every turn.
    4. Call await ctx.build_agent_context(agent_name, current_input) before
       each LLM call to get a fully assembled AgentContext.
    5. Call await ctx.finalize() when the workflow completes.
    """

    def __init__(
        self,
        session_id: str,
        patient_id: str,
        workflow_type: str = "medical_general",
        context_window_size: int = 10,
        semantic_results: int = 3,
    ) -> None:
        self.session_id = session_id
        self.patient_id = patient_id
        self.workflow_type = workflow_type
        self.context_window_size = context_window_size
        self.semantic_results = semantic_results

        # session memory (in-process)
        self._session_mem: SessionMemory = session_store.get_or_create(
            session_id=session_id,
            workflow_type=workflow_type,
            patient_id=patient_id,
        )

        # cached patient context (loaded on initialize)
        self._patient_context: dict[str, Any] = {}
        self._patient_memory_block: str = ""
        self._initialized: bool = False

    # ── initialization ────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """
        Load patient data from SQLite and pre-format the memory block.
        Call once at the start of every workflow.
        """
        self._patient_context = await persistent_mem.get_patient_context(
            self.patient_id
        )
        self._patient_memory_block = persistent_mem.format_for_prompt(
            self._patient_context
        )
        self._initialized = True
        log.info(
            "ConversationContext initialized for session=%s patient=%s",
            self.session_id,
            self.patient_id,
        )

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError(
                "ConversationContext not initialized. "
                "Call await ctx.initialize() first."
            )

    # ══════════════════════════════════════════════════════════════════════════
    #  MESSAGE MANAGEMENT
    # ══════════════════════════════════════════════════════════════════════════

    async def add_user_message(self, content: str) -> str:
        """
        Record a user message in:
        - SessionMemory (immediate, in-process)
        - SemanticMemory (embedded in ChromaDB for future retrieval)

        Returns the resolved content (with pronoun context injected if needed).
        """
        self._require_initialized()

        # 1. resolve pronouns / references before storing
        resolved = self._session_mem.resolve_pronoun_context(content)

        # 2. store in session memory
        self._session_mem.add_message(role="user", content=content)

        # 3. embed in semantic memory (fire and forget — don't block workflow)
        try:
            await semantic_mem.store_message(
                patient_id=self.patient_id,
                session_id=self.session_id,
                role="user",
                content=content,
                metadata={"workflow_type": self.workflow_type},
            )
        except Exception as exc:
            log.warning("Failed to store message in semantic memory: %s", exc)

        log.debug("User message added to context for session %s", self.session_id)
        return resolved

    async def add_assistant_message(
        self,
        content: str,
        agent_name: Optional[str] = None,
        token_count: Optional[int] = None,
    ) -> None:
        """
        Record an assistant/agent message in SessionMemory and SemanticMemory.
        """
        self._require_initialized()

        self._session_mem.add_message(
            role="assistant",
            content=content,
            agent_name=agent_name,
            token_count=token_count,
        )

        try:
            await semantic_mem.store_message(
                patient_id=self.patient_id,
                session_id=self.session_id,
                role="assistant",
                content=content,
                metadata={
                    "agent_name": agent_name or "",
                    "workflow_type": self.workflow_type,
                },
            )
        except Exception as exc:
            log.warning("Failed to store assistant message in semantic memory: %s", exc)

    async def add_system_event(self, event: str) -> None:
        """
        Record a system-level event (e.g. 'OCR completed', 'Emergency detected').
        Stored in session memory only — not embedded.
        """
        self._session_mem.add_message(role="system", content=event)

    # ══════════════════════════════════════════════════════════════════════════
    #  CONTEXT BUILDING
    # ══════════════════════════════════════════════════════════════════════════

    async def build_agent_context(
        self,
        agent_name: str,
        current_input: str,
        include_semantic: bool = True,
        semantic_doc_type: Optional[str] = None,
    ) -> AgentContext:
        """
        Assemble the complete context package for an agent's LLM call.

        Parameters
        ----------
        agent_name       : used for logging
        current_input    : the text the agent is currently processing
        include_semantic : whether to retrieve semantically similar past turns
        semantic_doc_type: filter semantic retrieval by type (message/diagnosis/claim)

        Returns
        -------
        AgentContext ready to be passed to an LLM call.
        """
        self._require_initialized()

        # 1. resolve current input
        resolved_input = self._session_mem.resolve_pronoun_context(current_input)

        # 2. recent message history for LLM
        recent_messages = self._session_mem.get_context_window(
            n=self.context_window_size
        )

        # 3. semantic context from past interactions
        semantic_context = ""
        if include_semantic and current_input.strip():
            try:
                similar = await semantic_mem.retrieve_similar(
                    patient_id=self.patient_id,
                    query=current_input,
                    n_results=self.semantic_results,
                    doc_type=semantic_doc_type,
                )
                if similar:
                    semantic_context = self._format_semantic_results(similar)
            except Exception as exc:
                log.warning(
                    "Semantic retrieval failed for agent %s: %s", agent_name, exc
                )

        # 4. session snapshot
        snapshot = self._session_mem.snapshot()

        log.debug(
            "Built agent context for %s | msgs=%d | semantic=%s",
            agent_name,
            len(recent_messages),
            "yes" if semantic_context else "no",
        )

        return AgentContext(
            system_prompt_memory=self._patient_memory_block,
            recent_messages=recent_messages,
            semantic_context=semantic_context,
            resolved_input=resolved_input,
            patient_context=self._patient_context,
            session_snapshot=snapshot,
        )

    @staticmethod
    def _format_semantic_results(results: list[dict[str, Any]]) -> str:
        """Format retrieved semantic memory results into a readable block."""
        lines: list[str] = []
        for r in results:
            meta = r.get("metadata", {})
            sim = r.get("similarity", 0)
            role = meta.get("role", "unknown")
            ts = meta.get("timestamp", "")[:10]
            doc = r.get("document", "")

            # only include high-similarity results
            if sim < 0.3:
                continue

            lines.append(
                f"[{ts}] [{role}] (similarity: {sim:.0%})\n{doc}"
            )

        return "\n---\n".join(lines) if lines else ""

    # ══════════════════════════════════════════════════════════════════════════
    #  DIAGNOSIS CONTEXT MANAGEMENT
    # ══════════════════════════════════════════════════════════════════════════

    def update_diagnosis(
        self,
        symptoms: Optional[list[str]] = None,
        severity: Optional[str] = None,
        onset: Optional[str] = None,
        provisional_diagnosis: Optional[str] = None,
        differential_diagnoses: Optional[list[str]] = None,
        emergency_detected: Optional[bool] = None,
        routing_decision: Optional[str] = None,
    ) -> None:
        """Update the diagnosis context in session memory."""
        self._session_mem.set_diagnosis_context(
            symptoms=symptoms,
            severity=severity,
            onset=onset,
            provisional_diagnosis=provisional_diagnosis,
            differential_diagnoses=differential_diagnoses,
            emergency_detected=emergency_detected,
            routing_decision=routing_decision,
        )

    def update_confidence(
        self,
        groq: Optional[float] = None,
        cohere: Optional[float] = None,
    ) -> None:
        """Update confidence scores in session memory."""
        self._session_mem.update_confidence(groq=groq, cohere=cohere)

    def get_diagnosis(self):
        """Return the current DiagnosisContext."""
        return self._session_mem.get_diagnosis_context()

    def get_confidence(self) -> dict[str, Optional[float]]:
        """Return current confidence scores."""
        d = self._session_mem.get_diagnosis_context()
        return {
            "groq": d.groq_confidence,
            "cohere": d.cohere_confidence,
            "final": d.final_confidence,
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  CLAIM CONTEXT MANAGEMENT
    # ══════════════════════════════════════════════════════════════════════════

    def update_claim(self, **kwargs: Any) -> None:
        """Update the insurance claim context in session memory."""
        self._session_mem.set_claim_context(**kwargs)

    def get_claim(self):
        """Return the current ClaimContext."""
        return self._session_mem.get_claim_context()

    # ══════════════════════════════════════════════════════════════════════════
    #  DOCUMENT MANAGEMENT
    # ══════════════════════════════════════════════════════════════════════════

    def register_document(
        self,
        doc_db_id: int,
        original_filename: str,
        doc_type: str,
        ocr_status: str,
        stored_path: str,
        extracted_text: Optional[str] = None,
        extracted_entities: Optional[dict] = None,
    ) -> None:
        """Register an uploaded document in session memory."""
        self._session_mem.add_document(
            doc_db_id=doc_db_id,
            original_filename=original_filename,
            doc_type=doc_type,
            ocr_status=ocr_status,
            stored_path=stored_path,
            extracted_text=extracted_text,
            extracted_entities=extracted_entities,
        )

    def update_document_ocr(
        self,
        doc_db_id: int,
        ocr_status: str,
        extracted_text: Optional[str] = None,
        extracted_entities: Optional[dict] = None,
    ) -> None:
        """Update OCR result for a document in session memory."""
        self._session_mem.update_document_ocr(
            doc_db_id=doc_db_id,
            ocr_status=ocr_status,
            extracted_text=extracted_text,
            extracted_entities=extracted_entities,
        )

    def get_documents(self) -> list:
        """Return all documents registered in this session."""
        return self._session_mem.get_documents()

    # ══════════════════════════════════════════════════════════════════════════
    #  SAFETY HELPERS (delegated to PersistentMemory)
    # ══════════════════════════════════════════════════════════════════════════

    async def check_allergy_conflicts(
        self, proposed_medicines: list[str]
    ) -> list[str]:
        """Return conflict warnings for proposed medicines vs known allergies."""
        return await persistent_mem.check_allergy_conflicts(
            self.patient_id, proposed_medicines
        )

    async def has_condition(self, keyword: str) -> bool:
        """Check if patient has a condition matching the keyword."""
        return await persistent_mem.has_condition(self.patient_id, keyword)

    async def is_on_medication(self, drug_keyword: str) -> bool:
        """Check if patient is on a medication matching the keyword."""
        return await persistent_mem.is_on_medication(self.patient_id, drug_keyword)

    # ══════════════════════════════════════════════════════════════════════════
    #  FINALIZATION
    # ══════════════════════════════════════════════════════════════════════════

    async def finalize(
        self,
        diagnosis: Optional[str] = None,
        symptoms: Optional[list[str]] = None,
        confidence: Optional[float] = None,
        routing_decision: Optional[str] = None,
    ) -> None:
        """
        Called when the workflow completes.
        - Embeds the final diagnosis summary in SemanticMemory
        - Leaves SessionMemory intact (destroyed by session_store.destroy() later)
        """
        self._require_initialized()

        # embed diagnosis summary if available
        if diagnosis and symptoms:
            try:
                await semantic_mem.store_diagnosis(
                    patient_id=self.patient_id,
                    session_id=self.session_id,
                    diagnosis=diagnosis,
                    symptoms=symptoms,
                    confidence=confidence,
                    routing_decision=routing_decision,
                )
                log.info(
                    "Diagnosis '%s' embedded in semantic memory for patient %s",
                    diagnosis,
                    self.patient_id,
                )
            except Exception as exc:
                log.warning("Failed to embed diagnosis in semantic memory: %s", exc)

        log.info(
            "ConversationContext finalized for session=%s", self.session_id
        )

    # ── convenience accessors ─────────────────────────────────────────────────

    @property
    def patient_context(self) -> dict[str, Any]:
        """Raw patient context dict."""
        return self._patient_context

    @property
    def session_memory(self) -> SessionMemory:
        """Direct access to the underlying SessionMemory object."""
        return self._session_mem

    def set(self, key: str, value: Any) -> None:
        """Store an arbitrary value in session memory metadata."""
        self._session_mem.set(key, value)

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve an arbitrary value from session memory metadata."""
        return self._session_mem.get(key, default)

    def message_count(self) -> int:
        return self._session_mem.message_count()

    def __repr__(self) -> str:
        return (
            f"<ConversationContext session={self.session_id} "
            f"patient={self.patient_id} "
            f"msgs={self.message_count()} "
            f"initialized={self._initialized}>"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  FACTORY FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

async def create_conversation_context(
    session_id: str,
    patient_id: str,
    workflow_type: str = "medical_general",
    context_window_size: int = 10,
    semantic_results: int = 3,
) -> ConversationContext:
    """
    Factory — create and initialize a ConversationContext in one call.

    Usage
    -----
        from backend.memory.conversation_context import create_conversation_context

        ctx = await create_conversation_context(
            session_id="CH_1091",
            patient_id="PAT_00291",
            workflow_type="medical_general",
        )
        # ctx is ready to use immediately
    """
    ctx = ConversationContext(
        session_id=session_id,
        patient_id=patient_id,
        workflow_type=workflow_type,
        context_window_size=context_window_size,
        semantic_results=semantic_results,
    )
    await ctx.initialize()
    return ctx

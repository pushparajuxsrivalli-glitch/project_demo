"""
MediGraph AI — Conversation Memory Agent
==========================================
Second node in every medical workflow (first after the Router Agent).

Responsibilities
----------------
- Load all three memory layers for the current session:
    1. SessionMemory      — in-process workflow state, message history
    2. SemanticMemory     — ChromaDB embeddings, similar past interactions
    3. PersistentMemory   — SQLite patient record (demographics, vitals,
                            allergies, history, prescriptions)

- Resolve pronoun / reference context in the user's latest message
  (e.g. "It got worse" → "[Context: 'fever' was discussed earlier] It got worse")

- Build the complete patient memory block (formatted for LLM system prompts)

- Retrieve semantically similar past interactions relevant to the current input

- Write all assembled context into LangGraph state so every downstream agent
  can access it without touching the memory layer directly

- Store the current user message in both SessionMemory and SemanticMemory

FIX applied
-----------
After assembling resolved_input the node now appends the OCR-extracted document
text (state["extracted_text"]) to resolved_input when a document is present.
This means the symptom analysis agent, diagnosis agent etc. all receive the
prescription / lab report content inside the input they already read — no
changes needed in any downstream agent.

LangGraph integration
---------------------
Reads from state:
    state["session_id"]       : str
    state["patient_id"]       : str
    state["workflow_type"]    : str
    state["user_message"]     : str
    state["trace_id"]         : str | None
    state["extracted_text"]   : str | None   ← NEW: OCR text from document pipeline
    state["doc_summary"]      : str | None   ← NEW: one-line doc summary
    state["has_document"]     : bool         ← NEW: whether a document was attached

Writes to state:
    state["resolved_input"]        : str   — pronoun-resolved user message (+ doc text if present)
    state["patient_memory_block"]  : str   — formatted for LLM system prompt
    state["patient_context"]       : dict  — raw patient data dict
    state["recent_messages"]       : list  — last N messages for LLM context
    state["semantic_context"]      : str   — relevant past interactions
    state["session_snapshot"]      : dict  — current session state
    state["memory_loaded"]         : bool  — True if memory loaded successfully
    state["context_window"]        : list  — LLM-ready message dicts
"""

from __future__ import annotations

import logging
from typing import Any, Optional

log = logging.getLogger("medigraph.conversation_memory_agent")

DEFAULT_CONTEXT_WINDOW   = 10
DEFAULT_SEMANTIC_RESULTS = 3


class ConversationMemoryAgent:
    """
    Assembles the full memory context for the current session turn.

    Coordinates all three memory layers:
      - SessionMemory    (in-process, current workflow state)
      - SemanticMemory   (ChromaDB embeddings, past similar interactions)
      - PersistentMemory (SQLite, full patient record)

    Does NOT call any LLM — pure context assembly.
    """

    def __init__(
        self,
        context_window_size: int = DEFAULT_CONTEXT_WINDOW,
        semantic_results: int = DEFAULT_SEMANTIC_RESULTS,
    ) -> None:
        self.context_window_size = context_window_size
        self.semantic_results = semantic_results

    async def run(
        self,
        session_id: str,
        patient_id: str,
        workflow_type: str,
        user_message: str,
        trace_id: Optional[str] = None,
        # FIX: accept doc fields so we can append OCR text to resolved_input
        extracted_text: str = "",
        doc_summary: str = "",
        has_document: bool = False,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "resolved_input":      user_message,
            "patient_memory_block": "",
            "patient_context":     {},
            "recent_messages":     [],
            "semantic_context":    "",
            "session_snapshot":    {},
            "context_window":      [],
            "memory_loaded":       False,
        }

        # ── 0. Backfill session_store from DB if cold ─────────────────────────
        try:
            from backend.memory.session_memory import session_store as _ss
            from backend.database.db_manager import db as _db
            from backend.database.models import ChatSession
            from sqlalchemy import select

            _existing = _ss.get(session_id)
            if _existing is None or _existing.message_count() == 0:
                async with _db._session_factory() as _s:
                    _result = await _s.execute(
                        select(ChatSession).where(ChatSession.session_id == session_id)
                    )
                    _chat = _result.scalar_one_or_none()
                    if _chat:
                        _msgs = await _db.get_messages(_chat.id)
                        _mem = _ss.get_or_create(
                            session_id=session_id,
                            workflow_type=workflow_type,
                            patient_id=patient_id,
                        )
                        for _m in _msgs:
                            if _m.sender in ("user", "assistant"):
                                _mem.add_message(
                                    role=_m.sender,
                                    content=_m.content,
                                    agent_name=getattr(_m, "agent_name", None),
                                )
                        log.info(
                            "Seeded session_store for session=%s with %d DB messages",
                            session_id, len(_msgs),
                        )
        except Exception as _exc:
            log.warning("DB backfill into session_store failed: %s", _exc)

        # ── 1. Load / create ConversationContext ─────────────────────────────
        ctx = await self._load_context(session_id, patient_id, workflow_type)
        if ctx is None:
            log.warning("Could not load ConversationContext for session=%s patient=%s", session_id, patient_id)
            return result

        # ── 2. Store user message in memory layers ────────────────────────────
        resolved_input = await self._store_user_message(ctx, user_message)

        # ── FIX: append OCR text so all downstream agents see the document ────
        # The document_pipeline_node runs in parallel with this node (for
        # prescription / report flows) but may complete before or after.
        # We re-read extracted_text here in case it was already written to state
        # by the parallel branch that finished first.  If it's still empty we
        # use whatever was passed in (may be "" for general flow — fine).
        if has_document and extracted_text:
            doc_header = "\n\n--- ATTACHED DOCUMENT ---\n"
            if doc_summary:
                doc_header += f"Summary: {doc_summary}\n\n"
            doc_header += "Full extracted text:\n"
            resolved_input = resolved_input + doc_header + extracted_text.strip()
            log.info(
                "Appended OCR text (%d chars) to resolved_input for session=%s",
                len(extracted_text), session_id,
            )

        result["resolved_input"] = resolved_input

        # ── 3. Build agent context (semantic memory retrieval) ────────────────
        agent_ctx = await self._build_agent_context(ctx, resolved_input)

        # ── 4. Populate result dict ───────────────────────────────────────────
        result["patient_memory_block"] = agent_ctx.system_prompt_memory
        result["patient_context"]      = agent_ctx.patient_context
        result["recent_messages"]      = agent_ctx.recent_messages
        result["semantic_context"]     = agent_ctx.semantic_context
        result["session_snapshot"]     = agent_ctx.session_snapshot
        result["context_window"]       = agent_ctx.recent_messages
        result["memory_loaded"]        = True

        log.info(
            "Memory loaded for session=%s patient=%s | msgs=%d | semantic=%s | has_doc=%s",
            session_id,
            patient_id,
            len(agent_ctx.recent_messages),
            "yes" if agent_ctx.semantic_context else "no",
            has_document,
        )

        return result

    # ── internal helpers ──────────────────────────────────────────────────────

    async def _load_context(self, session_id: str, patient_id: str, workflow_type: str):
        try:
            from backend.memory.conversation_context import create_conversation_context
            return await create_conversation_context(
                session_id=session_id,
                patient_id=patient_id,
                workflow_type=workflow_type,
                context_window_size=self.context_window_size,
                semantic_results=self.semantic_results,
            )
        except Exception as exc:
            log.error("Failed to create ConversationContext: %s", exc)
            return None

    async def _store_user_message(self, ctx, user_message: str) -> str:
        try:
            return await ctx.add_user_message(user_message)
        except Exception as exc:
            log.warning("Failed to store user message in memory: %s", exc)
            return user_message

    async def _build_agent_context(self, ctx, current_input: str):
        try:
            return await ctx.build_agent_context(
                agent_name="Conversation Memory Agent",
                current_input=current_input,
                include_semantic=True,
            )
        except Exception as exc:
            log.warning("Failed to build full agent context: %s", exc)
            from backend.memory.conversation_context import AgentContext
            return AgentContext(
                resolved_input=current_input,
                recent_messages=[],
                patient_context={},
                session_snapshot={},
            )


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY HELPER
# ══════════════════════════════════════════════════════════════════════════════

def build_system_prompt(
    agent_system_prompt: str,
    patient_memory_block: str,
    semantic_context: str = "",
) -> str:
    parts: list[str] = []
    if agent_system_prompt:
        parts.append(agent_system_prompt.strip())
    if patient_memory_block:
        parts.append(patient_memory_block.strip())
    if semantic_context:
        parts.append(
            "=== RELEVANT PAST INTERACTIONS ===\n"
            + semantic_context.strip()
            + "\n=================================="
        )
    return "\n\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

_agent = ConversationMemoryAgent()


async def conversation_memory_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node function for the Conversation Memory Agent.

    Reads from state:
        state["session_id"]     : str
        state["patient_id"]     : str
        state["workflow_type"]  : str
        state["user_message"]   : str
        state["trace_id"]       : str | None
        state["extracted_text"] : str | None   ← OCR output from document pipeline
        state["doc_summary"]    : str | None   ← one-line doc summary
        state["has_document"]   : bool

    Writes to state:
        state["resolved_input"]       : str   (includes OCR text when has_document)
        state["patient_memory_block"] : str
        state["patient_context"]      : dict
        state["recent_messages"]      : list
        state["semantic_context"]     : str
        state["session_snapshot"]     : dict
        state["context_window"]       : list
        state["memory_loaded"]        : bool
    """
    session_id    = state.get("session_id", "")
    patient_id    = state.get("patient_id", "")
    workflow_type = state.get("workflow_type", "medical_general")
    user_message  = state.get("user_message", "")
    trace_id      = state.get("trace_id")

    # FIX: read doc fields from state (populated by document_pipeline_node)
    extracted_text = state.get("extracted_text", "") or ""
    doc_summary    = state.get("doc_summary", "") or ""
    has_document   = state.get("has_document", False)

    if not session_id or not patient_id:
        log.error("conversation_memory_node: missing session_id or patient_id in state")
        return {**state, "memory_loaded": False, "resolved_input": user_message}

    memory_result = await _agent.run(
        session_id=session_id,
        patient_id=patient_id,
        workflow_type=workflow_type,
        user_message=user_message,
        trace_id=trace_id,
        extracted_text=extracted_text,
        doc_summary=doc_summary,
        has_document=has_document,
    )

    return {**state, **memory_result}


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST HELPER
# ══════════════════════════════════════════════════════════════════════════════

async def _demo():
    """Quick smoke-test — run with: python -m backend.agents.conversation_memory_agent"""
    import os
    os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")
    os.environ.setdefault("CHROMA_PERSIST_DIR", "./chroma_db")

    from backend.database.db_manager import db
    await db.init()

    agent = ConversationMemoryAgent()
    result = await agent.run(
        session_id="CH_1001",
        patient_id="PAT_00292",
        workflow_type="medical_general",
        user_message="I have been having fever for 3 days",
    )

    print("Memory loaded :", result["memory_loaded"])
    print("Resolved input:", result["resolved_input"])
    print("Context window:", len(result["context_window"]), "messages")
    print("Semantic ctx  :", result["semantic_context"][:100] if result["semantic_context"] else "none")
    print("\nPatient memory block:\n", result["patient_memory_block"][:500])


if __name__ == "__main__":
    import asyncio
    asyncio.run(_demo())

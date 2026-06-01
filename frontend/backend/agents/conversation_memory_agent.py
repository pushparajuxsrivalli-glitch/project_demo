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

Design
------
- This agent is PURELY a context assembler — it does NOT call an LLM.
- It is fast (<200ms typical) because:
    * PersistentMemory has a 60-second TTL cache
    * SemanticMemory retrieval is async and bounded (n_results=3)
    * SessionMemory is pure in-process

- If any layer fails (ChromaDB down, patient not found), the agent
  logs a warning and continues with partial context — it never raises.

LangGraph integration
---------------------
Reads from state:
    state["session_id"]       : str
    state["patient_id"]       : str
    state["workflow_type"]    : str
    state["user_message"]     : str
    state["trace_id"]         : str | None

Writes to state:
    state["resolved_input"]        : str   — pronoun-resolved user message
    state["patient_memory_block"]  : str   — formatted for LLM system prompt
    state["patient_context"]       : dict  — raw patient data dict
    state["recent_messages"]       : list  — last N messages for LLM context
    state["semantic_context"]      : str   — relevant past interactions
    state["session_snapshot"]      : dict  — current session state
    state["memory_loaded"]         : bool  — True if memory loaded successfully
    state["context_window"]        : list  — LLM-ready message dicts

Usage (standalone)
------------------
    from backend.agents.conversation_memory_agent import ConversationMemoryAgent

    agent = ConversationMemoryAgent()
    result = await agent.run(
        session_id="CH_1091",
        patient_id="PAT_00291",
        workflow_type="medical_general",
        user_message="It got worse today",
        trace_id="TRC-MED-1091-A3F2C8D1",
    )
    print(result["patient_memory_block"])
    print(result["resolved_input"])

Usage (inside LangGraph node)
-----------------------------
    from backend.agents.conversation_memory_agent import conversation_memory_node

    graph.add_node("conversation_memory", conversation_memory_node)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

log = logging.getLogger("medigraph.conversation_memory_agent")

# ── Context window sizes ──────────────────────────────────────────────────────
DEFAULT_CONTEXT_WINDOW   = 10   # last N messages sent to LLM
DEFAULT_SEMANTIC_RESULTS = 3    # top-K similar past interactions


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERSATION MEMORY AGENT
# ══════════════════════════════════════════════════════════════════════════════

class ConversationMemoryAgent:
    """
    Assembles the full memory context for the current session turn.

    This agent coordinates all three memory layers:
      - SessionMemory    (in-process, current workflow state)
      - SemanticMemory   (ChromaDB embeddings, past similar interactions)
      - PersistentMemory (SQLite, full patient record)

    It does NOT call any LLM — it is a pure context assembly node.
    """

    def __init__(
        self,
        context_window_size: int = DEFAULT_CONTEXT_WINDOW,
        semantic_results: int = DEFAULT_SEMANTIC_RESULTS,
    ) -> None:
        self.context_window_size = context_window_size
        self.semantic_results = semantic_results

    # ══════════════════════════════════════════════════════════════════════════
    #  MAIN RUN METHOD
    # ══════════════════════════════════════════════════════════════════════════

    async def run(
        self,
        session_id: str,
        patient_id: str,
        workflow_type: str,
        user_message: str,
        trace_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Assemble full memory context for one workflow turn.

        Parameters
        ----------
        session_id    : Active session ID (e.g. CH_1091)
        patient_id    : Patient's human-readable ID (e.g. PAT_00291)
        workflow_type : medical_general | medical_prescription | ...
        user_message  : The raw user message for this turn
        trace_id      : Optional trace ID for logging

        Returns
        -------
        dict with all context fields written to LangGraph state.
        """
        result: dict[str, Any] = {
            "resolved_input": user_message,
            "patient_memory_block": "",
            "patient_context": {},
            "recent_messages": [],
            "semantic_context": "",
            "session_snapshot": {},
            "context_window": [],
            "memory_loaded": False,
        }

        # ── 1. Load / create ConversationContext ─────────────────────────────
        ctx = await self._load_context(
            session_id=session_id,
            patient_id=patient_id,
            workflow_type=workflow_type,
        )

        if ctx is None:
            log.warning(
                "Could not load ConversationContext for session=%s patient=%s",
                session_id, patient_id,
            )
            return result

        # ── 2. Store user message in all memory layers ────────────────────────
        resolved_input = await self._store_user_message(ctx, user_message)
        result["resolved_input"] = resolved_input

        # ── 3. Build agent context (retrieves semantic memory) ────────────────
        agent_ctx = await self._build_agent_context(ctx, resolved_input)

        # ── 4. Populate result dict from agent context ────────────────────────
        result["patient_memory_block"] = agent_ctx.system_prompt_memory
        result["patient_context"]      = agent_ctx.patient_context
        result["recent_messages"]      = agent_ctx.recent_messages
        result["semantic_context"]     = agent_ctx.semantic_context
        result["session_snapshot"]     = agent_ctx.session_snapshot
        result["context_window"]       = agent_ctx.recent_messages   # LLM-ready format
        result["memory_loaded"]        = True

        log.info(
            "Memory loaded for session=%s patient=%s | msgs=%d | semantic=%s",
            session_id,
            patient_id,
            len(agent_ctx.recent_messages),
            "yes" if agent_ctx.semantic_context else "no",
        )

        return result

    # ══════════════════════════════════════════════════════════════════════════
    #  INTERNAL HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    async def _load_context(
        self,
        session_id: str,
        patient_id: str,
        workflow_type: str,
    ):
        """
        Load (or create) a ConversationContext for the session.
        Returns None if the patient cannot be found.
        """
        try:
            from backend.memory.conversation_context import create_conversation_context  # noqa

            ctx = await create_conversation_context(
                session_id=session_id,
                patient_id=patient_id,
                workflow_type=workflow_type,
                context_window_size=self.context_window_size,
                semantic_results=self.semantic_results,
            )
            return ctx
        except Exception as exc:
            log.error("Failed to create ConversationContext: %s", exc)
            return None

    async def _store_user_message(self, ctx, user_message: str) -> str:
        """
        Store the user message in SessionMemory and SemanticMemory.
        Returns the pronoun-resolved version of the message.
        """
        try:
            resolved = await ctx.add_user_message(user_message)
            return resolved
        except Exception as exc:
            log.warning("Failed to store user message in memory: %s", exc)
            return user_message

    async def _build_agent_context(self, ctx, current_input: str):
        """
        Build the full AgentContext (retrieves semantic memory).
        Falls back to a minimal context object on failure.
        """
        try:
            return await ctx.build_agent_context(
                agent_name="Conversation Memory Agent",
                current_input=current_input,
                include_semantic=True,
            )
        except Exception as exc:
            log.warning("Failed to build full agent context: %s", exc)
            # return a minimal fallback
            from backend.memory.conversation_context import AgentContext  # noqa
            return AgentContext(
                resolved_input=current_input,
                recent_messages=[],
                patient_context={},
                session_snapshot={},
            )


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY HELPER — builds the memory block string for agent prompts
# ══════════════════════════════════════════════════════════════════════════════

def build_system_prompt(
    agent_system_prompt: str,
    patient_memory_block: str,
    semantic_context: str = "",
) -> str:
    """
    Combine an agent's own system prompt with the patient memory block
    and semantic context into a single system prompt string.

    This is a convenience function for agents that receive the memory
    fields from LangGraph state and need to build their final system prompt.

    Parameters
    ----------
    agent_system_prompt  : The agent's own static system prompt.
    patient_memory_block : The formatted patient memory block from state.
    semantic_context     : Relevant past interactions from ChromaDB (optional).

    Returns
    -------
    A single combined system prompt string ready to pass to the LLM.

    Usage inside any downstream agent
    ----------------------------------
        system = build_system_prompt(
            agent_system_prompt=MY_AGENT_SYSTEM_PROMPT,
            patient_memory_block=state["patient_memory_block"],
            semantic_context=state.get("semantic_context", ""),
        )
        messages = [{"role": "system", "content": system}]
        messages += state["context_window"]
        messages.append({"role": "user", "content": state["resolved_input"]})
    """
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
        state["session_id"]    : str
        state["patient_id"]    : str
        state["workflow_type"] : str
        state["user_message"]  : str
        state["trace_id"]      : str | None

    Writes to state:
        state["resolved_input"]       : str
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

    if not session_id or not patient_id:
        log.error(
            "conversation_memory_node: missing session_id or patient_id in state"
        )
        return {
            **state,
            "memory_loaded": False,
            "resolved_input": user_message,
        }

    memory_result = await _agent.run(
        session_id=session_id,
        patient_id=patient_id,
        workflow_type=workflow_type,
        user_message=user_message,
        trace_id=trace_id,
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

    # NOTE: db must be initialized before running this demo
    from backend.database.db_manager import db  # noqa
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

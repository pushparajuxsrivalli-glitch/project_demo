"""
MediGraph AI — Context Manager
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("medigraph.context_manager")


class ContextManager:
    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}

    def create_session(self, session_id: str) -> dict[str, Any]:
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "messages": [],
                "workflow_history": [],
                "metadata": {},
            }
        return self.sessions[session_id]

    def get_context(self, session_id: str) -> dict[str, Any]:
        return self.sessions.get(session_id, {})

    def update_context(self, session_id: str, key: str, value: Any) -> None:
        if session_id not in self.sessions:
            self.create_session(session_id)

        self.sessions[session_id][key] = value

    def append_message(self, session_id: str, role: str, content: str) -> None:
        if session_id not in self.sessions:
            self.create_session(session_id)

        self.sessions[session_id]["messages"].append(
            {"role": role, "content": content}
        )

    def clear_context(self, session_id: str) -> None:
        if session_id in self.sessions:
            del self.sessions[session_id]


context_manager = ContextManager()

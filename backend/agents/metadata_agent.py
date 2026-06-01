"""
MediGraph AI — Metadata Enrichment Agent
=========================================
Adds structured metadata to extracted medical documents and workflows.
Runs after Entity Extraction Agent.

Responsibilities
----------------
- Generate workflow metadata
- Generate patient metadata
- Generate OCR metadata
- Generate trace metadata
- Add timestamps and workflow source tags
- Create retrieval-friendly metadata for ChromaDB

Writes enriched metadata into LangGraph state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

log = logging.getLogger("medigraph.metadata_agent")


@dataclass
class MetadataResult:

    metadata: dict[str, Any] = field(default_factory=dict)

    metadata_done: bool = False

    def to_state(self):

        return {
            "metadata": self.metadata,
            "metadata_done": self.metadata_done,
        }


class MetadataAgent:

    async def run(
        self,
        workflow_type: str,
        patient_id: str,
        session_id: str,
        doc_type: str,
    ):

        metadata = {
            "metadata_id": str(uuid4()),
            "workflow_type": workflow_type,
            "patient_id": patient_id,
            "session_id": session_id,
            "doc_type": doc_type,
            "generated_at": datetime.utcnow().isoformat(),
            "embedding_ready": True,
        }

        result = MetadataResult(
            metadata=metadata,
            metadata_done=True,
        )

        return result.to_state()


async def metadata_node(state: dict):

    agent = MetadataAgent()

    return await agent.run(
        workflow_type=state.get("workflow_type", "medical"),
        patient_id=state.get("patient_id", ""),
        session_id=state.get("session_id", ""),
        doc_type=state.get("doc_type", "unknown"),
    )
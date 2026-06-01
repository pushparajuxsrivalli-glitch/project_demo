"""
MediGraph AI — ChromaDB Manager
"""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings

log = logging.getLogger("medigraph.chroma_manager")


class ChromaManager:
    def __init__(self, persist_directory: str = "./chroma_db") -> None:
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.client.get_or_create_collection(
            name="medigraph_knowledge_base"
        )

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        return self.collection.query(
            query_texts=[query],
            n_results=top_k,
        )

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(ids=[document_id])

    def count_documents(self) -> int:
        return self.collection.count()


chroma_manager = ChromaManager()

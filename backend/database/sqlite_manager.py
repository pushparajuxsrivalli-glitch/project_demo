"""
MediGraph AI — SQLite Database Manager
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class SQLiteManager:
    def __init__(self, db_path: str = "backend/database/medigraph.db") -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def execute_query(
        self,
        query: str,
        params: tuple[Any, ...] = (),
    ) -> None:
        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute(query, params)

        conn.commit()
        conn.close()

    def fetch_all(
        self,
        query: str,
        params: tuple[Any, ...] = (),
    ) -> list[dict[str, Any]]:
        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute(query, params)

        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def fetch_one(
        self,
        query: str,
        params: tuple[Any, ...] = (),
    ) -> dict[str, Any] | None:
        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute(query, params)

        row = cursor.fetchone()
        conn.close()

        return dict(row) if row else None


sqlite_manager = SQLiteManager()

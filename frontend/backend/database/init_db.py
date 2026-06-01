"""
MediGraph AI — Database Initialization
"""

from __future__ import annotations

from backend.database.sqlite_manager import sqlite_manager


CREATE_CHAT_HISTORY_TABLE = """
CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


CREATE_CLAIMS_TABLE = """
CREATE TABLE IF NOT EXISTS insurance_claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT,
    patient_id TEXT,
    claim_amount REAL,
    validation_status TEXT,
    fraud_risk TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


CREATE_AUDIT_TABLE = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_type TEXT,
    event_name TEXT,
    event_data TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def initialize_database() -> None:
    sqlite_manager.execute_query(CREATE_CHAT_HISTORY_TABLE)
    sqlite_manager.execute_query(CREATE_CLAIMS_TABLE)
    sqlite_manager.execute_query(CREATE_AUDIT_TABLE)


if __name__ == "__main__":
    initialize_database()
    print("MediGraph database initialized successfully")

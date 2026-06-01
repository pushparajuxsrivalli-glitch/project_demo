"""
MediGraph AI — Patient Table Migration v2
==========================================
Adds extended demographics, emergency contact, lifestyle, insurance,
and about_me columns to the ``patients`` table.

Safe to run multiple times — uses ADD COLUMN IF NOT EXISTS equivalent
by catching the "duplicate column" error.

Usage
-----
    python -m backend.database.migrate_patient_v2
    # or
    python backend/database/migrate_patient_v2.py
"""

from __future__ import annotations

import sqlite3
import sys
import os

# ── locate the database ───────────────────────────────────────────────────────

_DB_PATHS = [
    os.path.join(os.path.dirname(__file__), "medigraph.db"),
    os.path.join(os.path.dirname(__file__), "..", "..", "sqlite_db", "medigraph.db"),
]

NEW_COLUMNS: list[tuple[str, str]] = [
    # extended demographics
    ("date_of_birth",               "VARCHAR(20)"),
    ("occupation",                  "VARCHAR(120)"),
    ("marital_status",              "VARCHAR(30)"),
    ("nationality",                 "VARCHAR(60)"),
    ("preferred_language",          "VARCHAR(40)"),
    # emergency contact
    ("emergency_contact_name",      "VARCHAR(120)"),
    ("emergency_contact_phone",     "VARCHAR(30)"),
    ("emergency_contact_relation",  "VARCHAR(60)"),
    # lifestyle
    ("smoking_status",              "VARCHAR(30)"),
    ("alcohol_use",                 "VARCHAR(30)"),
    ("activity_level",              "VARCHAR(30)"),
    ("diet_type",                   "VARCHAR(60)"),
    ("stress_level",                "VARCHAR(20)"),
    # insurance
    ("insurance_provider",          "VARCHAR(120)"),
    ("insurance_id",                "VARCHAR(60)"),
    ("aadhar_last4",                "VARCHAR(4)"),
    # ai-maintained summary
    ("about_me",                    "TEXT"),
]


def migrate(db_path: str) -> None:
    print(f"Migrating: {db_path}")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    added = 0
    skipped = 0
    for col_name, col_type in NEW_COLUMNS:
        try:
            cur.execute(f"ALTER TABLE patients ADD COLUMN {col_name} {col_type}")
            print(f"  + added  {col_name} {col_type}")
            added += 1
        except sqlite3.OperationalError as e:
            if "duplicate column" in str(e).lower():
                print(f"  ~ exists {col_name}")
                skipped += 1
            else:
                raise

    conn.commit()
    conn.close()
    print(f"Done — {added} columns added, {skipped} already existed.\n")


def main() -> None:
    found = False
    for path in _DB_PATHS:
        if os.path.exists(path):
            migrate(path)
            found = True

    if not found:
        print("No database file found at expected paths:")
        for p in _DB_PATHS:
            print(f"  {p}")
        print("Pass the db path as an argument: python migrate_patient_v2.py /path/to/medigraph.db")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        migrate(sys.argv[1])
    else:
        main()

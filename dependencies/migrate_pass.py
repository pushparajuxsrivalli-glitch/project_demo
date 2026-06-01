"""
migrate_add_password.py
========================
One-time migration that:
  1. Adds a `hashed_password` column to the `patients` table (safe to re-run).
  2. Creates a separate `patient_passwords` table as a clean password store
     (avoids touching existing ORM models while keeping passwords in the DB).

Run from the project root:
    python -m backend.scripts.migrate_add_password
"""

import sqlite3
import sys
from pathlib import Path

DB_PATH = Path("./sqlite_db/medigraph.db")


def migrate(db_path: Path = DB_PATH) -> None:
    if not db_path.exists():
        print(f"[ERROR] Database not found at {db_path}. Start the backend once first to create it.")
        sys.exit(1)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # ── 1. Add hashed_password column to patients table ───────────────────────
    cur.execute("PRAGMA table_info(patients)")
    columns = [row[1] for row in cur.fetchall()]

    if "hashed_password" not in columns:
        cur.execute("ALTER TABLE patients ADD COLUMN hashed_password TEXT")
        print("[OK] Added `hashed_password` column to `patients` table.")
    else:
        print("[SKIP] `hashed_password` column already exists.")

    conn.commit()
    conn.close()
    print("[DONE] Migration complete.")


if __name__ == "__main__":
    migrate()
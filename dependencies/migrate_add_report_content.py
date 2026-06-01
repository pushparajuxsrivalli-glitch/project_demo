"""
One-time migration script — adds report_content column to chat_sessions.
Run once from your project root:
    python migrate_add_report_content.py
"""
import sqlite3
import os
import sys

# Match the path from your .env DATABASE_URL
DB_PATH = os.getenv("SQLITE_DB_PATH", "./backend/database/medigraph.db")

# Strip the SQLAlchemy prefix if someone passes the full URL
if DB_PATH.startswith("sqlite"):
    DB_PATH = DB_PATH.split("///")[-1]

if not os.path.exists(DB_PATH):
    print(f"ERROR: Database not found at '{DB_PATH}'")
    print("Set SQLITE_DB_PATH env var or edit DB_PATH in this script.")
    sys.exit(1)

conn = sqlite3.connect(DB_PATH)
cur  = conn.cursor()

# Check if column already exists
cur.execute("PRAGMA table_info(chat_sessions)")
columns = [row[1] for row in cur.fetchall()]

if "report_content" in columns:
    print("Column 'report_content' already exists — nothing to do.")
else:
    cur.execute("ALTER TABLE chat_sessions ADD COLUMN report_content TEXT")
    conn.commit()
    print(f"SUCCESS: Added 'report_content' column to chat_sessions in {DB_PATH}")

conn.close()

#!/usr/bin/env python3
"""
MediGraph AI — Seed default admin and doctor accounts.

Run once after the first server start:
    python seed_users.py

Creates:
  admin  / admin123  (role: admin)
  doctor / doctor123 (role: doctor)

Both are auto-assigned to all existing patients.
Edit usernames/passwords below or pass via env vars before running.
"""

import asyncio
import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(__file__))

from backend.database.db_manager import db
from backend.utils.auth import hash_password

ADMIN_USERNAME  = os.getenv("SEED_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD  = os.getenv("SEED_ADMIN_PASSWORD", "admin123")
DOCTOR_USERNAME = os.getenv("SEED_DOCTOR_USERNAME", "doctor")
DOCTOR_PASSWORD = os.getenv("SEED_DOCTOR_PASSWORD", "doctor123")

DB_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./sqlite_db/medigraph.db")


async def seed():
    await db.init(DB_URL)

    created = []

    for username, password, role, full_name in [
        (ADMIN_USERNAME,  ADMIN_PASSWORD,  "admin",  "Platform Administrator"),
        (DOCTOR_USERNAME, DOCTOR_PASSWORD, "doctor", "Dr. Default"),
    ]:
        existing = await db.get_user_by_username(username)
        if existing:
            print(f"  [skip] {role} '{username}' already exists (id={existing.id})")
            user = existing
        else:
            user = await db.create_user(
                username=username,
                hashed_password=hash_password(password),
                role=role,
                full_name=full_name,
            )
            print(f"  [ok]   Created {role} '{username}' (id={user.id})")
            created.append(username)

        # Assign all existing patients to this user
        count = await db.assign_all_patients_to_user(user.id)
        print(f"         → {count} patients assigned to '{username}'")

    await db.close()
    print("\nSeeding complete.")
    if created:
        print("New accounts created:", ", ".join(created))
    print(f"\nAdmin login  → username: {ADMIN_USERNAME}  password: {ADMIN_PASSWORD}")
    print(f"Doctor login → username: {DOCTOR_USERNAME}  password: {DOCTOR_PASSWORD}")
    print("\nChange these passwords immediately in production!")


if __name__ == "__main__":
    asyncio.run(seed())

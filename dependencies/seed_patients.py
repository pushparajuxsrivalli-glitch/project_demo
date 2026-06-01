"""
seed_patients.py — Run this ONCE from your project root to fix the empty patients table.

    python seed_patients.py

What it does:
  - For every user row with role='patient', creates a matching patients row
    (using the username as patient_id and full_name as name)
  - Updates the user's patient_fk to point to the new patient row
  - Assigns the patient to all existing doctor/admin users
  - Idempotent: safe to run multiple times
"""

import asyncio
import os

from dotenv import load_dotenv
load_dotenv()

from backend.database.db_manager import db


async def seed():
    db_url = os.getenv(
        "DATABASE_URL",
        "sqlite+aiosqlite:///./backend/database/medigraph.db"
    )
    await db.init(db_url)

    # get all patient-role users
    patient_users = await db.list_users(role="patient", limit=1000)
    print(f"Found {len(patient_users)} patient user(s)")

    staff_users = (
        await db.list_users(role="doctor", limit=1000) +
        await db.list_users(role="admin",  limit=1000)
    )

    for user in patient_users:
        # check if patient row already exists
        existing = await db.get_patient_by_patient_id(user.username)

        if existing:
            print(f"  {user.username}: patient row already exists (db_id={existing.id})")
            patient = existing
        else:
            patient = await db.create_patient(
                name=user.full_name or user.username,
            )
            # create_patient auto-generates patient_id as PAT_XXXXX
            # we need it to match the username exactly
            from sqlalchemy import update
            from backend.database.models import Patient
            async with db.session() as s:
                await s.execute(
                    update(Patient)
                    .where(Patient.id == patient.id)
                    .values(patient_id=user.username)
                )
            # re-fetch with corrected patient_id
            patient = await db.get_patient_by_db_id(patient.id)
            print(f"  {user.username}: created patient row (db_id={patient.id})")

        # link patient_fk on user row
        await db.update_user(user.id, patient_fk=patient.id)

        # assign to all staff
        for staff in staff_users:
            await db.assign_patient_to_user(staff.id, patient.id)

    await db.close()
    print("\nDone — restart uvicorn now")


if __name__ == "__main__":
    asyncio.run(seed())

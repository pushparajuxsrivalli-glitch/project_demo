"""
MediGraph AI — Report Generation Agent
========================================
Runs AFTER the Summarization Agent in the normal_flow pipeline.

Responsibilities
----------------
- Persist the final clinical report to the database (ChatMessage / session record)
- Assemble a structured report_content string (Markdown) combining:
    * patient summary
    * provisional diagnosis + ICD code
    * differential diagnoses
    * recommended tests
    * prescription medicines
    * drug interaction alerts
    * next steps
- Set state["report_content"] and state["report_done"] = True
- Falls back gracefully — if any field is missing it just skips it

LangGraph integration
---------------------
Reads:  summary, patient_explanation, provisional_diagnosis, icd_code,
        differential_diagnoses, recommended_tests, prescription_medicines,
        interaction_report, next_steps, routing_decision, session_db_id,
        patient_id, session_id, final_confidence, groq_confidence,
        cohere_confidence
Writes: report_content, report_done
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("medigraph.report_generation_agent")


def _fmt_list(items: list, bullet: str = "- ") -> str:
    if not items:
        return "_None_"
    return "\n".join(f"{bullet}{i}" for i in items)


def _fmt_medicines(meds: list) -> str:
    if not meds:
        return "_None prescribed_"
    lines = []
    for m in meds:
        if isinstance(m, dict):
            name = m.get("name", m.get("medicine", str(m)))
            dose = m.get("dose", m.get("dosage", ""))
            freq = m.get("frequency", m.get("freq", ""))
            dur  = m.get("duration", "")
            parts = [name]
            if dose: parts.append(dose)
            if freq: parts.append(freq)
            if dur:  parts.append(dur)
            lines.append("- " + " | ".join(parts))
        else:
            lines.append(f"- {m}")
    return "\n".join(lines)


async def report_generation_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node — generate and persist the clinical report."""

    session_id  = state.get("session_id",  "unknown")
    patient_id  = state.get("patient_id",  "unknown")
    routing     = state.get("routing_decision", "normal_flow")

    log.info("Report generation START | session=%s patient=%s routing=%s",
             session_id, patient_id, routing)

    # ── assemble markdown report ──────────────────────────────────────────────
    diagnosis   = state.get("provisional_diagnosis", "")
    icd         = state.get("icd_code", "")
    differentials = state.get("differential_diagnoses", [])
    tests       = state.get("recommended_tests", [])
    meds        = state.get("prescription_medicines", [])
    interaction = state.get("interaction_report", "")
    next_steps  = state.get("next_steps", [])
    summary     = state.get("summary", state.get("patient_explanation", ""))
    confidence  = state.get("final_confidence", 0.0)

    lines = [
        f"# MediGraph Clinical Report",
        f"**Patient:** {patient_id}  |  **Session:** {session_id}",
        f"**Routing:** {routing}  |  **Confidence:** {confidence:.1f}%",
        "",
    ]

    if summary:
        lines += ["## Summary", summary, ""]

    if diagnosis:
        diag_line = f"**{diagnosis}**"
        if icd:
            diag_line += f"  _(ICD: {icd})_"
        lines += ["## Diagnosis", diag_line, ""]

    if differentials:
        lines += ["## Differential Diagnoses", _fmt_list(differentials), ""]

    if tests:
        lines += ["## Recommended Tests", _fmt_list(tests), ""]

    if meds:
        lines += ["## Prescribed Medicines", _fmt_medicines(meds), ""]

    if interaction:
        lines += ["## Drug Interaction Report", interaction, ""]

    if next_steps:
        lines += ["## Next Steps", _fmt_list(next_steps), ""]

    report_content = "\n".join(lines)

    # ── optionally persist to DB ──────────────────────────────────────────────
    session_db_id = state.get("session_db_id")
    if session_db_id:
        try:
            from backend.database.db_manager import db
            await db.update_session_report(
                session_db_id=session_db_id,
                report_content=report_content,
            )
        except Exception as exc:
            # Non-fatal — report is still available in state
            log.warning("Could not persist report to DB: %s", exc)

    log.info("Report generation DONE | session=%s | chars=%d",
             session_id, len(report_content))

    return {
        "report_content": report_content,
        "report_done":    True,
    }

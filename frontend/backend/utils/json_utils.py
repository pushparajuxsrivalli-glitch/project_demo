"""
MediGraph AI — JSON Utilities
==============================
Shared helpers for:
- cleaning markdown JSON
- parsing LLM responses
- safe fallback parsing
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

log = logging.getLogger("medigraph.json_utils")


def clean_json_markdown(raw: str) -> str:
    """
    Remove markdown fences from LLM JSON responses.
    """

    return re.sub(
        r"```(?:json)?|```",
        "",
        raw
    ).strip()


def safe_json_loads(
    raw: str,
    fallback: dict | None = None
) -> dict[str, Any]:
    """
    Safely parse JSON.
    """

    fallback = fallback or {}

    try:

        cleaned = clean_json_markdown(raw)

        return json.loads(cleaned)

    except Exception as exc:

        log.warning(
            "Could not parse JSON: %s",
            exc
        )

        return fallback


def extract_json_block(raw: str) -> str:
    """
    Extract probable JSON block from noisy output.
    """

    match = re.search(
        r"\{.*\}",
        raw,
        re.DOTALL
    )

    if match:
        return match.group(0)

    return raw
"""
MediGraph AI — Retry Utilities
================================
Shared retry helpers for:
- Groq
- Cohere
- ChromaDB
- OCR APIs
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from backend.utils.model_config import (
    MAX_RETRIES,
    RETRY_BACKOFF,
)

log = logging.getLogger("medigraph.retry_utils")


async def async_retry(
    func: Callable,
    *args,
    retries: int = MAX_RETRIES,
    backoff: int = RETRY_BACKOFF,
    **kwargs,
):
    """
    Retry async functions with exponential backoff.
    """

    last_error = None

    for attempt in range(retries):

        try:

            return await func(
                *args,
                **kwargs
            )

        except Exception as exc:

            last_error = exc

            wait_time = backoff ** attempt

            log.warning(
                "Retry %s failed: %s",
                attempt + 1,
                exc
            )

            await asyncio.sleep(wait_time)

    raise last_error
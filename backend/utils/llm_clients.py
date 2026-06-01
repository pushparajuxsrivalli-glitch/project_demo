"""
MediGraph AI — Enterprise LLM Client Layer
===========================================
Centralized abstraction layer for:
- Groq
- Cohere (v2 SDK compatible)
- async execution
- retries
- fallback handling
- JSON parsing

Used across:
- Diagnosis Agent
- Router Agent
- Guardrails Agent
- Confidence Score Agent
- Emergency Agent
- Summarization Agent
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from dotenv import load_dotenv

from backend.utils.json_utils import (
    safe_json_loads,
)

from backend.utils.model_config import (
    COHERE_PRIMARY_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    GROQ_PRIMARY_MODEL,
)

load_dotenv()

log = logging.getLogger("medigraph.llm_clients")

_groq_client = None
_cohere_client = None


# ══════════════════════════════════════════════════════════════════════════════
#  CLIENT INITIALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def get_groq_client():

    global _groq_client

    if _groq_client is None:

        try:

            from groq import Groq

            _groq_client = Groq(
                api_key=os.getenv("GROQ_API_KEY")
            )

            log.info("Groq client initialized.")

        except Exception as exc:

            log.warning("Groq init failed: %s", exc)
            return None

    return _groq_client


def get_cohere_client():
    """
    Returns a Cohere ClientV2 instance (cohere SDK v5+).
    Falls back gracefully if the SDK is not installed or key is missing.
    """
    global _cohere_client

    if _cohere_client is None:

        try:

            import cohere

            # SDK v5+ uses ClientV2; v4 used Client — try v2 first, fall back
            client_cls = getattr(cohere, "ClientV2", None) or getattr(cohere, "Client", None)
            if client_cls is None:
                raise ImportError("No compatible Cohere client class found")

            _cohere_client = client_cls(
                api_key=os.getenv("COHERE_API_KEY")
            )

            log.info("Cohere client initialized (class=%s).", client_cls.__name__)

        except Exception as exc:

            log.warning("Cohere init failed: %s", exc)
            return None

    return _cohere_client


# ══════════════════════════════════════════════════════════════════════════════
#  GROQ CALL
# ══════════════════════════════════════════════════════════════════════════════

async def groq_chat_completion(
    system_prompt: str,
    user_prompt: str,
    model: str = GROQ_PRIMARY_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:

    groq = get_groq_client()

    if not groq:
        raise RuntimeError("Groq client unavailable.")

    def _call():

        response = groq.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return (
            response
            .choices[0]
            .message.content
            .strip()
        )

    return await asyncio.to_thread(_call)


# ══════════════════════════════════════════════════════════════════════════════
#  COHERE CALL  (v5 ClientV2 — uses messages API, not generate/chat)
# ══════════════════════════════════════════════════════════════════════════════

async def cohere_chat_completion(
    system_prompt: str,
    user_prompt: str,
    model: str = COHERE_PRIMARY_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """
    Calls Cohere using the v2 messages API (SDK v5+).
    The old cohere.Client.chat(preamble=...) and .generate() are gone in v5.
    ClientV2.chat() uses an OpenAI-style messages list.
    """
    cohere_client = get_cohere_client()

    if not cohere_client:
        raise RuntimeError("Cohere client unavailable.")

    def _call():
        # ClientV2.chat() — standard messages format
        response = cohere_client.chat(
            model=model,
            messages=[
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # v2 response: response.message.content[0].text
        content = response.message.content
        if isinstance(content, list) and content:
            return content[0].text.strip()
        # fallback for older SDK shape
        return str(content).strip()

    return await asyncio.to_thread(_call)


# ══════════════════════════════════════════════════════════════════════════════
#  PARSED JSON CALLS
# ══════════════════════════════════════════════════════════════════════════════

async def groq_json_completion(
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:

    raw = await groq_chat_completion(
        system_prompt,
        user_prompt
    )

    return safe_json_loads(raw)


async def cohere_json_completion(
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:

    raw = await cohere_chat_completion(
        system_prompt,
        user_prompt
    )

    return safe_json_loads(raw)


# ══════════════════════════════════════════════════════════════════════════════
#  DUAL LLM EXECUTION
# ══════════════════════════════════════════════════════════════════════════════

async def dual_llm_completion(
    system_prompt: str,
    user_prompt: str,
):

    groq_task = asyncio.create_task(
        groq_json_completion(
            system_prompt,
            user_prompt
        )
    )

    cohere_task = asyncio.create_task(
        cohere_json_completion(
            system_prompt,
            user_prompt
        )
    )

    groq_result, cohere_result = await asyncio.gather(
        groq_task,
        cohere_task,
        return_exceptions=True
    )

    if isinstance(groq_result, Exception):

        log.warning("Groq failed: %s", groq_result)
        groq_result = None

    if isinstance(cohere_result, Exception):

        log.warning("Cohere failed: %s", cohere_result)
        cohere_result = None

    return {
        "groq": groq_result,
        "cohere": cohere_result,
    }

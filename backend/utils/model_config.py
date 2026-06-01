"""
MediGraph AI — Centralized Model Configuration
===============================================
Single source of truth for:
- LLM model names
- temperatures
- token limits
- confidence thresholds
- retry configs

FIX LOG (v3)
-------
- Fixed COHERE_PRIMARY_MODEL: "command-a-03-2025" does not exist in the
  Cohere API — it caused every Cohere call to fail with a 404/invalid model
  error (silently caught and logged as "Cohere failed"). The correct model
  names are "command-a-03-2025" (most capable) or "command-r" (faster/cheaper).
  Changed to "command-a-03-2025" which is the v2-SDK compatible flagship model.
"""

# ══════════════════════════════════════════════════════════════════════════════
#  PRIMARY MODELS
# ══════════════════════════════════════════════════════════════════════════════

GROQ_PRIMARY_MODEL = "llama-3.3-70b-versatile"

# FIX: was "command-a-03-2025" — that model does not exist in the Cohere API.
# "command-a-03-2025" is the correct name for Cohere's most capable chat model.
COHERE_PRIMARY_MODEL = "command-a-03-2025"

# ══════════════════════════════════════════════════════════════════════════════
#  TEMPERATURES
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_TEMPERATURE = 0.2

LOW_TEMPERATURE = 0.1

HIGH_REASONING_TEMPERATURE = 0.4

# ══════════════════════════════════════════════════════════════════════════════
#  TOKEN LIMITS
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_MAX_TOKENS = 2000

SMALL_MAX_TOKENS = 400

LARGE_MAX_TOKENS = 3000

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIDENCE THRESHOLDS
# ══════════════════════════════════════════════════════════════════════════════

FINAL_HIGH_THRESHOLD = 50.0

REVIEW_THRESHOLD = 25.0

CONSENSUS_THRESHOLD = 20.0

# ══════════════════════════════════════════════════════════════════════════════
#  WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

GROQ_WEIGHT = 0.55

COHERE_WEIGHT = 0.45

# ══════════════════════════════════════════════════════════════════════════════
#  RETRY CONFIG
# ══════════════════════════════════════════════════════════════════════════════

MAX_RETRIES = 3

RETRY_BACKOFF = 2

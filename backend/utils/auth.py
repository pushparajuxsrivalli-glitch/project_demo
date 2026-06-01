"""
MediGraph AI — JWT Authentication Helpers
==========================================
Provides:
  - Token creation (access + refresh)
  - Token verification / decoding
  - FastAPI dependency → get_current_patient()
  - Password hashing utilities (bcrypt via passlib)

Usage in a FastAPI route
------------------------
    from backend.utils.auth import get_current_patient, create_access_token

    @router.post("/login")
    async def login(form: LoginForm):
        ...
        token = create_access_token({"sub": patient.patient_id})
        return {"access_token": token, "token_type": "bearer"}

    @router.get("/me")
    async def me(patient = Depends(get_current_patient)):
        return patient

Environment variables expected in .env
---------------------------------------
    JWT_SECRET_KEY      — random 32+ char secret (required)
    JWT_ALGORITHM       — default HS256
    ACCESS_TOKEN_EXPIRE_MINUTES   — default 60
    REFRESH_TOKEN_EXPIRE_DAYS     — default 7
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────────────────

SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "CHANGE_ME_IN_PRODUCTION_USE_32_CHARS_MIN")
ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
REFRESH_TOKEN_EXPIRE_DAYS: int = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

# ── Password hashing ──────────────────────────────────────────────────────────
# We call bcrypt directly instead of going through passlib's CryptContext.
# Passlib's bcrypt wrapper raises "password cannot be longer than 72 bytes"
# during its internal backend-detection probe when using newer bcrypt versions.
# Calling bcrypt.hashpw / bcrypt.checkpw directly avoids that probe entirely.
# We still truncate to 72 bytes explicitly so the behaviour is always defined.

import bcrypt as _bcrypt_lib


def _truncate(plain: str) -> bytes:
    """Encode to UTF-8 and hard-cap at 72 bytes (bcrypt's internal limit)."""
    return plain.encode("utf-8")[:72]


def hash_password(plain: str) -> str:
    """Return a bcrypt hash of the plain-text password."""
    return _bcrypt_lib.hashpw(_truncate(plain), _bcrypt_lib.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Return True if plain matches the stored bcrypt hash."""
    try:
        return _bcrypt_lib.checkpw(_truncate(plain), hashed.encode("utf-8"))
    except Exception:
        return False


# ── Token models ──────────────────────────────────────────────────────────────

class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenPayload(BaseModel):
    sub: str                    # patient_id string e.g. "PAT_00291"
    role: str = "patient"       # patient | doctor | admin
    exp: datetime | None = None
    iat: datetime | None = None
    jti: str | None = None      # unique token ID (future revocation support)


# ── Token creation ────────────────────────────────────────────────────────────

def _build_token(
    data: dict[str, Any],
    expires_delta: timedelta,
    token_type: str = "access",
) -> str:
    """
    Internal helper — embed claims into a signed JWT.

    Always adds:
      iat  — issued-at
      exp  — expiry
      type — "access" or "refresh"
    """
    now = datetime.now(tz=timezone.utc)
    payload = {
        **data,
        "iat": now,
        "exp": now + expires_delta,
        "type": token_type,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def create_access_token(
    data: dict[str, Any],
    expires_delta: timedelta | None = None,
) -> str:
    """
    Create a short-lived access token.

    Parameters
    ----------
    data : dict
        Must include "sub" (patient_id) and optionally "role".
    expires_delta : timedelta, optional
        Override the default ACCESS_TOKEN_EXPIRE_MINUTES.
    """
    delta = expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    return _build_token(data, delta, token_type="access")


def create_refresh_token(
    data: dict[str, Any],
    expires_delta: timedelta | None = None,
) -> str:
    """
    Create a long-lived refresh token.

    Parameters
    ----------
    data : dict
        Must include "sub" (patient_id).
    expires_delta : timedelta, optional
        Override the default REFRESH_TOKEN_EXPIRE_DAYS.
    """
    delta = expires_delta or timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    return _build_token(data, delta, token_type="refresh")


def create_token_pair(patient_id: str, role: str = "patient") -> TokenPair:
    """
    Convenience — create both access and refresh tokens in one call.
    Returned as a TokenPair model ready to be sent to the client.
    """
    base_data = {"sub": patient_id, "role": role}
    return TokenPair(
        access_token=create_access_token(base_data),
        refresh_token=create_refresh_token({"sub": patient_id}),
    )


# ── Token verification ────────────────────────────────────────────────────────

_credentials_exception = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials",
    headers={"WWW-Authenticate": "Bearer"},
)


def decode_token(token: str, expected_type: str = "access") -> TokenPayload:
    """
    Decode and validate a JWT.

    Raises
    ------
    HTTPException 401  if token is expired, invalid, or wrong type.
    """
    try:
        raw = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise _credentials_exception

    if raw.get("type") != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Expected {expected_type} token, got {raw.get('type')}",
            headers={"WWW-Authenticate": "Bearer"},
        )

    subject = raw.get("sub")
    if not subject:
        raise _credentials_exception

    return TokenPayload(
        sub=subject,
        role=raw.get("role", "patient"),
        exp=datetime.fromtimestamp(raw["exp"], tz=timezone.utc) if "exp" in raw else None,
        iat=datetime.fromtimestamp(raw["iat"], tz=timezone.utc) if "iat" in raw else None,
        jti=raw.get("jti"),
    )


def refresh_access_token(refresh_token: str) -> str:
    """
    Validate a refresh token and issue a new access token.

    Raises HTTPException 401 if the refresh token is invalid.
    """
    payload = decode_token(refresh_token, expected_type="refresh")
    return create_access_token({"sub": payload.sub, "role": payload.role})


# ── FastAPI dependencies ──────────────────────────────────────────────────────

_bearer_scheme = HTTPBearer(auto_error=True)


async def get_current_patient(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
) -> TokenPayload:
    """
    FastAPI dependency — extract and validate the bearer token from the
    Authorization header.

    Returns a TokenPayload with .sub = patient_id and .role.

    Usage
    -----
        @router.get("/protected")
        async def protected(user = Depends(get_current_patient)):
            return {"patient_id": user.sub}
    """
    return decode_token(credentials.credentials, expected_type="access")


async def require_doctor(
    current: TokenPayload = Depends(get_current_patient),
) -> TokenPayload:
    """
    FastAPI dependency — restricts an endpoint to users with role 'doctor' or 'admin'.

    Usage
    -----
        @router.post("/approve")
        async def approve(user = Depends(require_doctor)):
            ...
    """
    if current.role not in ("doctor", "admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Doctor or admin access required",
        )
    return current


async def require_admin(
    current: TokenPayload = Depends(get_current_patient),
) -> TokenPayload:
    """FastAPI dependency — restricts an endpoint to admin users only."""
    if current.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current


# ── Utility: extract patient_id without raising ───────────────────────────────

def try_decode_token(token: str) -> TokenPayload | None:
    """
    Silently decode a token.  Returns None on any error.
    Useful for optional auth (e.g. WebSocket handshake).
    """
    try:
        return decode_token(token)
    except HTTPException:
        return None

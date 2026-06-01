"""
MediGraph AI — FastAPI Application Entry Point
===============================================
Starts the FastAPI server, registers all routers, configures CORS,
mounts the WebSocket streaming endpoint, initialises the database,
and wires up startup / shutdown lifecycle hooks.

Run
---
    uvicorn backend.main:app --reload --port 8000

Environment variables (all loaded from .env via python-dotenv)
--------------------------------------------------------------
    JWT_SECRET_KEY                  — required
    GROQ_API_KEY                    — required
    COHERE_API_KEY                  — required
    LANGSMITH_API_KEY               — optional (tracing)
    DATABASE_URL                    — default sqlite+aiosqlite:///./sqlite_db/medigraph.db
    CHROMA_PERSIST_DIR              — default ./chroma_db
    UPLOADED_DOCS_DIR               — default ./uploaded_docs
    CORS_ORIGINS                    — comma-separated, default http://localhost:5801
    LOG_LEVEL                       — default INFO
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Load .env before anything reads os.getenv ─────────────────────────────────
load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("medigraph.main")

# ── Database singleton ────────────────────────────────────────────────────────
from backend.database.db_manager import db  # noqa: E402  (after load_dotenv)

# ── Route imports ─────────────────────────────────────────────────────────────
from backend.api.auth_routes      import router as auth_router       # noqa: E402
from backend.api.chat_routes      import router as chat_router       # noqa: E402
from backend.api.insurance_routes import router as insurance_router  # noqa: E402
from backend.api.upload_routes    import router as upload_router     # noqa: E402
from backend.api.trace_routes     import router as trace_router      # noqa: E402
from backend.api.websocket_routes import router as ws_router         # noqa: E402
from backend.api.admin_routes     import router as admin_router      # noqa: E402
from backend.api.doctor_routes    import router as doctor_router     # noqa: E402
from backend.api.patient_routes   import router as patient_router    # noqa: E402
# ══════════════════════════════════════════════════════════════════════════════
#  LIFESPAN — startup & shutdown
# ══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Everything before `yield` runs at startup;
    everything after runs at shutdown.
    """
    # ── Startup ───────────────────────────────────────────────────────────────
    log.info("━━━ MediGraph AI — starting up ━━━")

    # 1. Database
    db_url = os.getenv(
        "DATABASE_URL",
        "sqlite+aiosqlite:///./sqlite_db/medigraph.db",
    )
    await db.init(db_url)
    log.info("Database ready: %s", db_url)

    # 2. Uploaded docs directory
    docs_dir = os.getenv("UPLOADED_DOCS_DIR", "./uploaded_docs")
    for sub in ("prescriptions", "reports", "bills"):
        os.makedirs(os.path.join(docs_dir, sub), exist_ok=True)
    log.info("Upload directories ready under %s", docs_dir)

    # 3. ChromaDB persist dir
    chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    os.makedirs(chroma_dir, exist_ok=True)
    log.info("ChromaDB persist dir: %s", chroma_dir)

    # 4. SQLite DB dir
    os.makedirs("./sqlite_db", exist_ok=True)

    # 5. Semantic memory (ChromaDB embeddings)
    try:
        from backend.memory.semantic_memory import semantic_mem
        await semantic_mem.init()
        log.info("SemanticMemory initialised")
    except Exception as _sem_exc:
        log.warning("SemanticMemory init skipped (non-fatal): %s", _sem_exc)

    # 6. Insurance knowledge base (ChromaDB)
    try:
        from backend.rag.insurance_rag import insurance_rag
        # force=True re-seeds even if the collection exists but is empty
        # (can happen when a previous startup created the collection but
        #  failed before inserting any documents).
        current_count = await insurance_rag.count()
        log.info("Insurance KB current doc count: %d", current_count)
        seeded = await insurance_rag.seed_knowledge_base(force=current_count == 0)
        final_count = await insurance_rag.count()
        log.info("Insurance knowledge base ready: %d documents (seeded %d)", final_count, seeded)
    except Exception as _ins_exc:
        log.warning("Insurance RAG seed failed (non-fatal): %s", _ins_exc, exc_info=True)

    log.info("━━━ MediGraph AI — all systems nominal ━━━")

    yield  # ── application runs here ──────────────────────────────────────────

    # ── Shutdown ──────────────────────────────────────────────────────────────
    log.info("━━━ MediGraph AI — shutting down ━━━")
    await db.close()
    log.info("Database connection pool closed.")


# ══════════════════════════════════════════════════════════════════════════════
#  APP INSTANCE
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="MediGraph AI",
    description=(
        "Enterprise-grade agentic healthcare intelligence & insurance "
        "validation platform powered by LangGraph, LangChain, Groq, and Cohere."
    ),
    version="2.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ══════════════════════════════════════════════════════════════════════════════
#  MIDDLEWARE
# ══════════════════════════════════════════════════════════════════════════════

_raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:5801,http://localhost:5801")
CORS_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
log.info("CORS enabled for: %s", CORS_ORIGINS)


# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL EXCEPTION HANDLER
# ══════════════════════════════════════════════════════════════════════════════

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": str(exc),
            "path": str(request.url),
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTERS
# ══════════════════════════════════════════════════════════════════════════════

app.include_router(auth_router,      prefix="/api/auth",      tags=["Auth"])
app.include_router(chat_router,      prefix="/api/chat",      tags=["Medical Chat"])
app.include_router(insurance_router, prefix="/api/insurance", tags=["Insurance"])
app.include_router(upload_router,    prefix="/api/upload",    tags=["Documents"])
app.include_router(trace_router,     prefix="/api/trace",     tags=["Trace & Status"])
app.include_router(ws_router,        prefix="/api/ws",        tags=["WebSocket"])
app.include_router(admin_router,     prefix="/api/admin",   tags=["Admin"])
app.include_router(doctor_router,    prefix="/api/doctor",  tags=["Doctor / Human-in-the-Loop"])
app.include_router(patient_router,   prefix="/api/patient", tags=["Patient Self-Edit"])

# ══════════════════════════════════════════════════════════════════════════════
#  HEALTH & ROOT ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/", tags=["Root"])
async def root():
    """Platform identity check."""
    return {
        "platform": "MediGraph AI",
        "version": "2.1.0",
        "status": "online",
        "docs": "/docs",
    }


@app.get("/health", tags=["Root"])
async def health():
    """
    Lightweight health probe used by load balancers / monitoring.
    Returns 200 if the database is reachable.
    """
    try:
        kpis = await db.get_dashboard_kpis()
        db_ok = True
    except Exception as exc:
        log.warning("Health check — DB error: %s", exc)
        db_ok = False
        kpis = {}

    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "ok" if db_ok else "error",
        "total_sessions": kpis.get("total_sessions", "n/a"),
        "total_claims": kpis.get("total_claims", "n/a"),
    }


@app.get("/api/dashboard/kpis", tags=["Dashboard"])
async def dashboard_kpis():
    """
    Aggregate KPI snapshot for the frontend dashboard.
    Returns counts and averages across sessions, claims, and documents.
    """
    return await db.get_dashboard_kpis()


# ══════════════════════════════════════════════════════════════════════════════
#  DEV ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=True,
        log_level=LOG_LEVEL.lower(),
    )

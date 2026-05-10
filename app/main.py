"""
FastAPI application entry point.

Wires together all routers, middleware, and lifecycle hooks.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings, UPLOAD_DIR
from app.core.logger import setup_logging
from app.core.middleware import setup_middleware
from app.database.session import init_db, close_db, close_redis
from app.api import auth, admin, conversations, chat, rag_routes, pages, upload, health
from app.rag import init_knowledge_base

logger = setup_logging(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting up — initializing database…")
    try:
        await init_db()
    except Exception as e:
        logger.warning("Database init failed (will retry on first request)", error=str(e))

    logger.info("Starting up — initializing knowledge base…")
    try:
        init_knowledge_base()
    except Exception as e:
        logger.warning("Knowledge base init failed", error=str(e))

    logger.info("Starting up — initializing LangChain agent…")
    try:
        chat.init_agent()
        logger.info("Agent initialized successfully")
    except Exception as e:
        logger.error("Failed to create agent", error=str(e))

    yield

    logger.info("Shutting down — closing connections…")
    await close_db()
    await close_redis()


app = FastAPI(
    title="AI Chat API",
    description="Medical AI Chat with RAG — FastAPI + LangChain + FAISS",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS — allow specific origins from settings (not wildcard in production)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Application middleware (logging, rate limit, exception handler)
# ---------------------------------------------------------------------------
setup_middleware(app)

# ---------------------------------------------------------------------------
# Static file serving
# ---------------------------------------------------------------------------
if UPLOAD_DIR.exists():
    app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(auth.router)            # /api/auth/*
app.include_router(admin.router)           # /api/admin/*
app.include_router(conversations.router)   # /api/conversations/*
app.include_router(chat.router)            # /api/chat/*
app.include_router(rag_routes.router)      # /api/rag/*
app.include_router(upload.router)          # /api/upload/*
app.include_router(pages.router)           # /, /login, /rag, /admin
app.include_router(health.router)          # /health, /ready

# ---------------------------------------------------------------------------
# Optional: API v1 prefix mirrored for versioned access
# ---------------------------------------------------------------------------
# To enable versioned routes alongside existing ones:
#   from fastapi import APIRouter
#   v1 = APIRouter(prefix="/api/v1")
#   v1.include_router(auth.router)
#   app.include_router(v1)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower(),
    )

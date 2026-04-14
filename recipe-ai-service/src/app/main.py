"""
app/main.py
────────────
FastAPI application factory.

Startup sequence:
  1. Load embedding model (sentence-transformer)
  2. Load FAISS index + recipe metadata
  3. Load intent classifier (sklearn pipeline)
  4. Register all routers
  5. Configure CORS for .NET backend
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.app.core.config import get_settings
from src.app.core.dependencies import (
    get_embedding_service,
    get_intent_service,
    get_vector_search_service,
)
from src.app.core.logging import logger, setup_logging
from src.app.routes import chat, health, recipes

# ── Lifespan (replaces deprecated on_event) ───────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all ML models on startup; release on shutdown."""
    setup_logging()
    logger.info("═" * 60)
    logger.info("  Recipe AI Service — Starting up")
    logger.info("═" * 60)

    try:
        logger.info("Loading embedding model …")
        get_embedding_service()

        logger.info("Loading FAISS index …")
        get_vector_search_service()

        logger.info("Loading intent classifier …")
        get_intent_service()

        logger.info("All services ready ✓")
        logger.info("═" * 60)
    except Exception as exc:
        logger.critical(f"Startup failed: {exc}")
        raise

    yield  # ── Application running ──

    logger.info("Recipe AI Service — Shutting down")


# ── Application factory ───────────────────────────────────────────


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Recipe AI Service",
        description=(
            "Multilingual Recipe Chatbot & Recommendation System\n\n"
            "Supports Arabic + English queries with:\n"
            "- Semantic search (FAISS)\n"
            "- Intent classification (12 classes)\n"
            "- Hybrid recommendations\n"
            "- Nutrition QA (RAG)\n"
            "- Gemini-powered responses"
        ),
        version="1.0.0",
        docs_url=f"{settings.api_prefix}/docs",
        redoc_url=f"{settings.api_prefix}/redoc",
        openapi_url=f"{settings.api_prefix}/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ───────────────────────────────────────────────────
    prefix = settings.api_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(recipes.router, prefix=prefix)

    # ── Global exception handler ──────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.exception(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Please try again."},
        )

    return app


# ── Entry point ───────────────────────────────────────────────────
app = create_app()

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        workers=1,
    )

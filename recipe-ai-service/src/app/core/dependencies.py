"""
core/dependencies.py
─────────────────────
FastAPI dependency injection container.

All services are initialised ONCE at startup and injected into route
handlers via FastAPI's Depends() mechanism.  This avoids repeated model
loading and keeps memory usage low.

Usage in route handlers:
    @router.post("/chat")
    async def chat(
        request: ChatRequest,
        orchestrator: ChatOrchestrator = Depends(get_chat_orchestrator),
    ): ...
"""

from __future__ import annotations

from functools import lru_cache

from src.app.services.embedding_service import EmbeddingService
from src.app.services.filter_service import FilterService
from src.app.services.gemini_service import GeminiService
from src.app.services.intent_service import IntentService
from src.app.services.nutrition_service import NutritionService
from src.app.services.recommendation_service import RecommendationService
from src.app.services.vector_search_service import VectorSearchService


# ── Singleton factories ───────────────────────────────────────────


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    svc = EmbeddingService()
    svc.load()
    return svc


@lru_cache(maxsize=1)
def get_vector_search_service() -> VectorSearchService:
    embedder = get_embedding_service()
    svc = VectorSearchService(embedder)
    svc.load()
    return svc


@lru_cache(maxsize=1)
def get_intent_service() -> IntentService:
    svc = IntentService()
    svc.load()
    return svc


@lru_cache(maxsize=1)
def get_filter_service() -> FilterService:
    return FilterService()


@lru_cache(maxsize=1)
def get_recommendation_service() -> RecommendationService:
    return RecommendationService(
        vector_search=get_vector_search_service(),
        filter_service=get_filter_service(),
    )


@lru_cache(maxsize=1)
def get_nutrition_service() -> NutritionService:
    return NutritionService(vector_search=get_vector_search_service())


@lru_cache(maxsize=1)
def get_gemini_service() -> GeminiService:
    return GeminiService()


# ── Chat orchestrator (imported lazily to avoid circular imports) ─


def get_chat_orchestrator():
    """Return the singleton ChatOrchestrator (imported lazily)."""
    from src.app.services.chat_orchestrator import ChatOrchestrator

    return ChatOrchestrator(
        intent_service=get_intent_service(),
        vector_search=get_vector_search_service(),
        filter_service=get_filter_service(),
        recommendation_service=get_recommendation_service(),
        nutrition_service=get_nutrition_service(),
        gemini_service=get_gemini_service(),
    )

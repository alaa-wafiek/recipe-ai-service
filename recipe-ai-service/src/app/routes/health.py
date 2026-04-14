"""
routes/health.py
─────────────────
Health check endpoint for load balancers and monitoring.
Returns status of each service component.
"""

from fastapi import APIRouter, Depends

from src.app.core.dependencies import (
    get_intent_service,
    get_vector_search_service,
)
from src.app.models.schemas import HealthResponse

router = APIRouter(tags=["Health"])

APP_VERSION = "1.0.0"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
)
async def health_check(
    vector_search=Depends(get_vector_search_service),
    intent_service=Depends(get_intent_service),
) -> HealthResponse:
    services = {}

    # FAISS index
    try:
        n = vector_search._index.ntotal if vector_search._index else 0
        services["faiss"] = f"ok ({n} vectors)"
    except Exception as e:
        services["faiss"] = f"error: {e}"

    # Intent classifier
    try:
        intent_service._assert_loaded()
        services["intent_classifier"] = "ok"
    except Exception as e:
        services["intent_classifier"] = f"error: {e}"

    # Embedding model
    try:
        from src.app.core.dependencies import get_embedding_service
        emb = get_embedding_service()
        emb._assert_loaded()
        services["embedding_model"] = f"ok ({emb._model_name})"
    except Exception as e:
        services["embedding_model"] = f"error: {e}"

    overall = "healthy" if all("ok" in v for v in services.values()) else "degraded"

    return HealthResponse(
        status=overall,
        version=APP_VERSION,
        services=services,
    )

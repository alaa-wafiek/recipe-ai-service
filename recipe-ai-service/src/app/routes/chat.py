"""
routes/chat.py
──────────────
Primary chat endpoint consumed by the .NET backend.

POST /ai-service/chat
  → Full pipeline: intent → retrieval → filter → Gemini → response

POST /ai-service/intent
  → Intent classification only (lightweight, <5ms)
"""

from fastapi import APIRouter, Depends, HTTPException, status

from src.app.core.dependencies import get_chat_orchestrator, get_intent_service
from src.app.core.logging import logger
from src.app.models.schemas import (
    ChatRequest,
    ChatResponse,
    IntentRequest,
    IntentResponse,
)
from src.app.services.chat_orchestrator import ChatOrchestrator
from src.app.services.intent_service import IntentService

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "",
    response_model=ChatResponse,
    summary="Main chat endpoint",
    description=(
        "Full AI pipeline: language detection → intent classification → "
        "semantic retrieval → filtering → Gemini response generation.\n\n"
        "Consumed by the .NET backend after each user message."
    ),
)
async def chat(
    request: ChatRequest,
    orchestrator: ChatOrchestrator = Depends(get_chat_orchestrator),
) -> ChatResponse:
    """
    Primary chat endpoint.

    The .NET backend sends the user message here and receives
    a fully structured response including recipe list, missing
    ingredients, and action suggestions.
    """
    try:
        response = await orchestrator.process(request)
        logger.info(
            f"Chat processed | intent={response.intent.value} "
            f"recipes={len(response.recipes)} lang={response.language_detected}"
        )
        return response

    except Exception as exc:
        logger.exception(f"Chat pipeline error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat processing failed: {str(exc)}",
        )


@router.post(
    "/intent",
    response_model=IntentResponse,
    summary="Intent classification only",
    description="Lightweight endpoint that returns only the classified intent.",
)
async def classify_intent(
    request: IntentRequest,
    intent_service: IntentService = Depends(get_intent_service),
) -> IntentResponse:
    """Classify user intent without running the full pipeline."""
    try:
        intent, confidence, top_intents = intent_service.classify(request.message)
        return IntentResponse(
            intent=intent,
            confidence=confidence,
            top_intents=top_intents,
        )
    except Exception as exc:
        logger.exception(f"Intent classification error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

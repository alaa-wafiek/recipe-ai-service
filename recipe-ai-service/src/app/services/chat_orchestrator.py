"""
services/chat_orchestrator.py
──────────────────────────────
Central orchestration pipeline for the recipe chatbot.

Full pipeline:
  User Input
    → Language Detection
    → Intent Classification
    → Route to appropriate service(s)
    → Filtering (if applicable)
    → Gemini response generation
    → Action suggestion generation
    → ChatResponse assembly

This is the single entry point for all chat interactions.
Each intent follows a specific sub-pipeline tailored to its needs.
"""

from __future__ import annotations

import uuid
from typing import List, Optional, Tuple

from src.app.core.logging import logger
from src.app.models.schemas import (
    ActionSuggestion,
    ChatRequest,
    ChatResponse,
    FilterParams,
    IntentLabel,
    Recipe,
)
from src.app.services.filter_service import FilterService
from src.app.services.gemini_service import GeminiService
from src.app.services.intent_service import IntentService
from src.app.services.nutrition_service import NutritionService
from src.app.services.recommendation_service import RecommendationService
from src.app.services.vector_search_service import VectorSearchService
from src.app.utils.language_utils import detect_language


class ChatOrchestrator:
    """
    Coordinates all AI services to produce a unified ChatResponse.

    Each intent maps to a dedicated handler method:
        _handle_ingredient_search
        _handle_recommend_similar
        _handle_filter_*
        _handle_nutrition_question
        _handle_cart_action
        _handle_general_chat
    """

    def __init__(
        self,
        intent_service: IntentService,
        vector_search: VectorSearchService,
        filter_service: FilterService,
        recommendation_service: RecommendationService,
        nutrition_service: NutritionService,
        gemini_service: GeminiService,
    ) -> None:
        self._intent = intent_service
        self._search = vector_search
        self._filter = filter_service
        self._recommend = recommendation_service
        self._nutrition = nutrition_service
        self._gemini = gemini_service

    # ── Main pipeline ─────────────────────────────────────────────

    async def process(self, request: ChatRequest) -> ChatResponse:
        """
        Execute the full chat pipeline for a single user request.

        Args:
            request: Validated ChatRequest from the API layer.

        Returns:
            Fully populated ChatResponse.
        """
        session_id = request.session_id or str(uuid.uuid4())
        message = request.message

        # 1. Language detection
        language = request.language or detect_language(message)
        if language not in ("ar", "en"):
            language = "en"

        logger.info(f"[{session_id}] Processing: '{message[:60]}…' lang={language}")

        # 2. Intent classification
        intent, confidence, top_intents = self._intent.classify(message)
        logger.info(f"[{session_id}] Intent: {intent.value} ({confidence:.2f})")

        # 3. Route to intent handler
        recipes, extra_context, missing_ings = await self._route(
            request, intent, language
        )

        # 4. Apply request-level filters (if provided alongside intent)
        if request.filters and recipes:
            recipes = self._filter.apply(recipes, request.filters)

        # 5. Generate Gemini response
        response_text = await self._gemini.generate_response(
            user_message=message,
            intent=intent,
            recipes=recipes,
            language=language,
            extra_context=extra_context,
        )

        # 6. Generate action suggestions
        actions = self._gemini.generate_action_suggestions(intent, recipes)

        return ChatResponse(
            response=response_text,
            intent=intent,
            recipes=recipes[:8],  # cap at 8 for frontend
            missing_ingredients=missing_ings,
            action_suggestions=actions,
            session_id=session_id,
            language_detected=language,
            confidence=confidence,
        )

    # ── Intent router ─────────────────────────────────────────────

    async def _route(
        self,
        request: ChatRequest,
        intent: IntentLabel,
        language: str,
    ) -> Tuple[List[Recipe], Optional[str], List[str]]:
        """
        Route to the correct sub-pipeline based on intent.

        Returns:
            (recipes, extra_context, missing_ingredients)
        """
        msg = request.message
        filters = request.filters

        # ── Semantic search intents ───────────────────────────────
        if intent == IntentLabel.INGREDIENT_SEARCH:
            return await self._handle_ingredient_search(msg, filters)

        if intent == IntentLabel.RECOMMEND_SIMILAR:
            return await self._handle_recommend_similar(
                msg, request.context_recipe_id, filters
            )

        # ── Filter intents ────────────────────────────────────────
        if intent in (
            IntentLabel.FILTER_DIET,
            IntentLabel.FILTER_CUISINE,
            IntentLabel.FILTER_MEAL,
            IntentLabel.FILTER_DIFFICULTY,
            IntentLabel.FILTER_TIME,
            IntentLabel.FILTER_SERVINGS,
            IntentLabel.ALLERGY_FILTER,
        ):
            return await self._handle_filter_intent(msg, intent, filters)

        # ── Nutrition ─────────────────────────────────────────────
        if intent == IntentLabel.NUTRITION_QUESTION:
            return await self._handle_nutrition_question(
                msg, request.context_recipe_id
            )

        # ── Cart action ───────────────────────────────────────────
        if intent == IntentLabel.CART_ACTION:
            return await self._handle_cart_action(msg, request.context_recipe_id)

        # ── General chat (fallback semantic search) ───────────────
        return await self._handle_general_chat(msg)

    # ── Sub-pipelines ─────────────────────────────────────────────

    async def _handle_ingredient_search(
        self, message: str, filters: Optional[FilterParams]
    ) -> Tuple[List[Recipe], None, List[str]]:
        """Search by ingredients mentioned in the message."""
        results = self._search.search(message, top_k=15)
        recipes = [r for r, _ in results]

        if filters:
            recipes = self._filter.apply(recipes, filters)

        # Detect missing ingredients (best-effort, no user pantry here)
        missing: List[str] = []
        return recipes, None, missing

    async def _handle_recommend_similar(
        self,
        message: str,
        context_recipe_id: Optional[str],
        filters: Optional[FilterParams],
    ) -> Tuple[List[Recipe], None, List[str]]:
        """Recommend recipes similar to the current context or query."""
        if context_recipe_id:
            recipes = self._recommend.recommend_similar(
                recipe_id=context_recipe_id,
                top_k=10,
                filters=filters,
            )
        else:
            # Fall back to semantic search
            results = self._search.search(message, top_k=10)
            recipes = [r for r, _ in results]
            if filters:
                recipes = self._filter.apply(recipes, filters)

        return recipes, None, []

    async def _handle_filter_intent(
        self,
        message: str,
        intent: IntentLabel,
        existing_filters: Optional[FilterParams],
    ) -> Tuple[List[Recipe], None, List[str]]:
        """Apply semantic search + filter based on intent and message."""
        # Broad semantic search to get candidates
        results = self._search.search(message, top_k=30)
        recipes = [r for r, _ in results]

        # Build filter params from intent + message if not provided
        params = existing_filters or self._infer_filters(message, intent)
        if params:
            recipes = self._filter.apply(recipes, params)

        return recipes, None, []

    async def _handle_nutrition_question(
        self,
        message: str,
        context_recipe_id: Optional[str],
    ) -> Tuple[List[Recipe], Optional[str], List[str]]:
        """Answer a nutrition question using grounded dataset data."""
        context = self._nutrition.get_nutrition_context(
            question=message,
            recipe_id=context_recipe_id,
            top_k=5,
        )
        recipes = context["recipes"]
        extra_context = context["context_text"]
        return recipes, extra_context, []

    async def _handle_cart_action(
        self,
        message: str,
        context_recipe_id: Optional[str],
    ) -> Tuple[List[Recipe], None, List[str]]:
        """Handle cart add/remove — return the context recipe."""
        recipes: List[Recipe] = []
        if context_recipe_id:
            recipe = self._search.get_recipe_by_id(context_recipe_id)
            if recipe:
                recipes = [recipe]
        else:
            # Try to find the recipe mentioned in the message
            results = self._search.search(message, top_k=3)
            recipes = [r for r, _ in results]

        return recipes, None, []

    async def _handle_general_chat(
        self, message: str
    ) -> Tuple[List[Recipe], None, List[str]]:
        """General cooking chat — perform semantic search as context."""
        results = self._search.search(message, top_k=5)
        recipes = [r for r, _ in results]
        return recipes, None, []

    # ── Filter inference ──────────────────────────────────────────

    @staticmethod
    def _infer_filters(message: str, intent: IntentLabel) -> Optional[FilterParams]:
        """
        Naive keyword-based filter extraction from the message.
        For production, replace this with an entity extraction model.
        """
        msg_lower = message.lower()
        params: dict = {}

        # Diet detection
        diet_keywords = {
            "vegan": "vegan", "نباتي": "vegan",
            "vegetarian": "vegetarian",
            "keto": "keto", "كيتو": "keto",
            "gluten": "gluten_free", "غلوتين": "gluten_free",
            "halal": "halal", "حلال": "halal",
        }
        diets = [v for k, v in diet_keywords.items() if k in msg_lower]
        if diets:
            params["diet"] = diets

        # Time detection (e.g. "under 30 minutes" / "أقل من 30 دقيقة")
        import re
        time_match = re.search(r"(\d+)\s*(min|minute|دقيقة|دقائق)", msg_lower)
        if time_match:
            params["max_time_min"] = int(time_match.group(1))

        # Difficulty
        if any(w in msg_lower for w in ["easy", "simple", "سهل", "بسيط"]):
            params["difficulty"] = "easy"
        elif any(w in msg_lower for w in ["hard", "difficult", "صعب"]):
            params["difficulty"] = "hard"

        # Servings
        servings_match = re.search(r"(\d+)\s*(person|people|شخص|أشخاص)", msg_lower)
        if servings_match:
            params["servings"] = int(servings_match.group(1))

        # Allergens
        allergen_keywords = {
            "nut": "nuts", "peanut": "peanuts",
            "dairy": "dairy", "milk": "dairy", "حليب": "dairy",
            "egg": "eggs", "بيض": "eggs",
            "shellfish": "shellfish", "fish": "fish",
        }
        allergens = [v for k, v in allergen_keywords.items() if k in msg_lower]
        if allergens and intent == IntentLabel.ALLERGY_FILTER:
            params["allergens_exclude"] = allergens

        return FilterParams(**params) if params else None

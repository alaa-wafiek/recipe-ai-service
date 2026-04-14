"""
services/gemini_service.py
──────────────────────────
Integration with Google Gemini API (gemini-1.5-flash).

Responsibilities:
  - Prompt construction (system + context + user message)
  - API call with retry logic
  - Response extraction
  - Language-aware response formatting

All prompts are structured so that Gemini acts as a knowledgeable
recipe assistant grounded in the retrieved context — preventing
hallucination and keeping responses relevant.
"""

from __future__ import annotations

import asyncio
import time
from typing import List, Optional

import google.generativeai as genai

from src.app.core.config import get_settings
from src.app.core.logging import logger
from src.app.models.schemas import ActionSuggestion, IntentLabel, Recipe

# ── System prompt ────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are a helpful, multilingual recipe assistant.
You help users discover recipes, answer cooking and nutrition questions,
and provide personalised recommendations.

Rules:
1. Always respond in the SAME language the user wrote in.
   - If the user wrote in Arabic → respond fully in Arabic.
   - If the user wrote in English → respond in English.
   - If mixed → match the dominant language.
2. Be friendly, concise, and practical.
3. Only reference recipes and nutrition data provided in the context.
   Do NOT invent recipes or nutrition values.
4. If you suggest a recipe, mention key highlights (time, diet tags).
5. For cart actions, confirm what was added/removed clearly.
6. Keep responses under 300 words unless a detailed explanation is needed.
"""


class GeminiService:
    """Wraps the Gemini generative model for recipe chatbot responses."""

    def __init__(self) -> None:
        settings = get_settings()
        genai.configure(api_key=settings.gemini_api_key)
        self._model = genai.GenerativeModel(
            model_name=settings.gemini_model,
            system_instruction=_SYSTEM_PROMPT,
        )

    # ── Public API ────────────────────────────────────────────────

    async def generate_response(
        self,
        user_message: str,
        intent: IntentLabel,
        recipes: List[Recipe],
        language: str = "en",
        extra_context: Optional[str] = None,
        max_retries: int = 3,
    ) -> str:
        """
        Generate a natural language response grounded in recipe context.

        Args:
            user_message:  Original user message.
            intent:        Detected intent label.
            recipes:       Retrieved/filtered recipes for context.
            language:      Detected language ('ar' | 'en').
            extra_context: Additional context (e.g. nutrition table).
            max_retries:   Number of API retry attempts.

        Returns:
            Generated response string.
        """
        prompt = self._build_prompt(
            user_message, intent, recipes, language, extra_context
        )

        for attempt in range(1, max_retries + 1):
            try:
                response = await asyncio.to_thread(
                    self._model.generate_content, prompt
                )
                text = response.text.strip()
                logger.debug(f"Gemini response ({len(text)} chars) ✓")
                return text

            except Exception as exc:
                logger.warning(f"Gemini attempt {attempt}/{max_retries} failed: {exc}")
                if attempt < max_retries:
                    await asyncio.sleep(2**attempt)  # exponential back-off

        # Fallback response if all retries fail
        return self._fallback_response(intent, recipes, language)

    def generate_action_suggestions(
        self,
        intent: IntentLabel,
        recipes: List[Recipe],
    ) -> List[ActionSuggestion]:
        """
        Generate contextual action suggestions based on intent and results.

        Returns:
            List of ActionSuggestion objects for the frontend to render as buttons.
        """
        suggestions: List[ActionSuggestion] = []

        if intent in (IntentLabel.INGREDIENT_SEARCH, IntentLabel.RECOMMEND_SIMILAR):
            if recipes:
                suggestions.append(
                    ActionSuggestion(
                        label="View Full Recipe",
                        action="open_recipe",
                        payload={"recipe_id": recipes[0].id},
                    )
                )
                suggestions.append(
                    ActionSuggestion(
                        label="Add to Cart",
                        action="add_to_cart",
                        payload={"recipe_id": recipes[0].id},
                    )
                )

        if intent == IntentLabel.CART_ACTION:
            suggestions.append(
                ActionSuggestion(
                    label="View Cart",
                    action="navigate",
                    payload={"route": "/cart"},
                )
            )

        if intent in (IntentLabel.FILTER_DIET, IntentLabel.ALLERGY_FILTER):
            suggestions.append(
                ActionSuggestion(
                    label="Adjust Filters",
                    action="open_filters",
                    payload={},
                )
            )

        if intent == IntentLabel.NUTRITION_QUESTION and recipes:
            suggestions.append(
                ActionSuggestion(
                    label="See Nutrition Details",
                    action="open_nutrition",
                    payload={"recipe_id": recipes[0].id},
                )
            )

        return suggestions

    # ── Prompt construction ───────────────────────────────────────

    def _build_prompt(
        self,
        user_message: str,
        intent: IntentLabel,
        recipes: List[Recipe],
        language: str,
        extra_context: Optional[str],
    ) -> str:
        """Build a structured prompt with grounding context."""
        parts: List[str] = []

        # Intent hint
        parts.append(f"[Intent detected: {intent.value}]")
        parts.append(f"[User language: {language}]")

        # Recipe context (max 5 to stay within token budget)
        if recipes:
            parts.append("\n--- Available Recipes ---")
            for r in recipes[:5]:
                recipe_info = [f"• {r.name}"]
                if r.cuisine:
                    recipe_info.append(f"  Cuisine: {r.cuisine}")
                if r.total_time_min:
                    recipe_info.append(f"  Time: {r.total_time_min} min")
                if r.diet_tags:
                    recipe_info.append(f"  Diet: {', '.join(r.diet_tags)}")
                if r.servings:
                    recipe_info.append(f"  Servings: {r.servings}")
                if r.nutrition and r.nutrition.calories:
                    recipe_info.append(f"  Calories: {r.nutrition.calories:.0f} kcal")
                parts.append("\n".join(recipe_info))
            parts.append("--- End Recipes ---\n")

        # Extra context (nutrition tables, etc.)
        if extra_context:
            parts.append(extra_context)
            parts.append("")

        # User message
        parts.append(f"User: {user_message}")
        parts.append("Assistant:")

        return "\n".join(parts)

    # ── Fallback ──────────────────────────────────────────────────

    @staticmethod
    def _fallback_response(
        intent: IntentLabel,
        recipes: List[Recipe],
        language: str,
    ) -> str:
        """Hard-coded fallback if Gemini API is unavailable."""
        if language == "ar":
            if recipes:
                names = "، ".join(r.name_ar or r.name for r in recipes[:3])
                return f"وجدت لك هذه الوصفات: {names}. هل تريد معرفة المزيد عن إحداها؟"
            return "عذراً، لم أتمكن من معالجة طلبك. يرجى المحاولة مرة أخرى."
        else:
            if recipes:
                names = ", ".join(r.name for r in recipes[:3])
                return f"Here are some recipes for you: {names}. Would you like more details?"
            return "Sorry, I couldn't process your request. Please try again."

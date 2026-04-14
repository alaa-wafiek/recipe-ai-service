"""
services/nutrition_service.py
──────────────────────────────
Nutrition question-answering module.

Design (RAG-style):
  1. Retrieve relevant recipes via semantic search
  2. Extract structured nutrition data from the dataset
  3. Pass grounded context + user question to Gemini for reasoning
  4. Return a factual, grounded answer (not hallucinated)

This ensures the LLM only reasons over real data from the dataset —
preventing nutrition hallucinations which are a common failure mode.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.app.core.logging import logger
from src.app.models.schemas import NutritionInfo, Recipe
from src.app.services.vector_search_service import VectorSearchService


class NutritionService:
    """Answers nutrition questions grounded in dataset nutrition fields."""

    def __init__(self, vector_search: VectorSearchService) -> None:
        self._search = vector_search

    # ── Public API ────────────────────────────────────────────────

    def get_nutrition_context(
        self,
        question: str,
        recipe_id: Optional[str] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Build a grounded nutrition context for LLM reasoning.

        Args:
            question:  User's nutrition question.
            recipe_id: If provided, focus on this specific recipe.
            top_k:     Number of recipes to retrieve if no recipe_id.

        Returns:
            Dict containing:
                - recipes:         List of relevant Recipe objects
                - nutrition_table: Formatted nutrition data string
                - context_text:    Full grounding context for the LLM
        """
        if recipe_id:
            recipe = self._search.get_recipe_by_id(recipe_id)
            recipes = [recipe] if recipe else []
        else:
            candidates = self._search.search(question, top_k=top_k)
            recipes = [r for r, _ in candidates]

        nutrition_table = self._build_nutrition_table(recipes)
        context_text = self._build_context(question, recipes, nutrition_table)

        return {
            "recipes": recipes,
            "nutrition_table": nutrition_table,
            "context_text": context_text,
        }

    def extract_highlighted_nutrients(
        self, recipe: Recipe, question: str
    ) -> Dict[str, Any]:
        """
        Identify which nutrients are relevant to the user's question.

        Returns:
            Dict of nutrient_name → value for highlighted nutrients.
        """
        if not recipe.nutrition:
            return {}

        question_lower = question.lower()
        highlights: Dict[str, Any] = {}
        nutrition = recipe.nutrition

        keyword_map = {
            "calories": ("calories", nutrition.calories),
            "calorie": ("calories", nutrition.calories),
            "protein": ("protein_g", nutrition.protein_g),
            "carb": ("carbs_g", nutrition.carbs_g),
            "carbohydrate": ("carbs_g", nutrition.carbs_g),
            "fat": ("fat_g", nutrition.fat_g),
            "fiber": ("fiber_g", nutrition.fiber_g),
            "sugar": ("sugar_g", nutrition.sugar_g),
            "sodium": ("sodium_mg", nutrition.sodium_mg),
            "salt": ("sodium_mg", nutrition.sodium_mg),
        }

        for keyword, (field, value) in keyword_map.items():
            if keyword in question_lower and value is not None:
                highlights[field] = value

        # If no specific nutrient found, return all available
        if not highlights and nutrition:
            for field, value in nutrition.model_dump().items():
                if value is not None:
                    highlights[field] = value

        return highlights

    # ── Private helpers ───────────────────────────────────────────

    @staticmethod
    def _build_nutrition_table(recipes: List[Recipe]) -> str:
        """Format nutrition data as a readable text table."""
        if not recipes:
            return "No nutrition data available."

        lines = ["Recipe Nutrition Information:"]
        lines.append("─" * 60)

        for recipe in recipes:
            lines.append(f"\n📖 {recipe.name}")
            if not recipe.nutrition:
                lines.append("  No nutrition data.")
                continue
            n = recipe.nutrition
            if n.calories is not None:
                lines.append(f"  Calories:  {n.calories:.0f} kcal")
            if n.protein_g is not None:
                lines.append(f"  Protein:   {n.protein_g:.1f} g")
            if n.carbs_g is not None:
                lines.append(f"  Carbs:     {n.carbs_g:.1f} g")
            if n.fat_g is not None:
                lines.append(f"  Fat:       {n.fat_g:.1f} g")
            if n.fiber_g is not None:
                lines.append(f"  Fiber:     {n.fiber_g:.1f} g")
            if n.sugar_g is not None:
                lines.append(f"  Sugar:     {n.sugar_g:.1f} g")
            if n.sodium_mg is not None:
                lines.append(f"  Sodium:    {n.sodium_mg:.0f} mg")

        return "\n".join(lines)

    @staticmethod
    def _build_context(
        question: str, recipes: List[Recipe], nutrition_table: str
    ) -> str:
        """Build the full grounding context string passed to the LLM."""
        recipe_names = ", ".join(r.name for r in recipes) if recipes else "None"

        return (
            f"User Question: {question}\n\n"
            f"Relevant Recipes: {recipe_names}\n\n"
            f"{nutrition_table}\n\n"
            "Answer the user's nutrition question using ONLY the data above. "
            "If the data is insufficient, say so clearly. "
            "Be precise and helpful. Support both Arabic and English responses."
        )

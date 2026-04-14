"""
services/recommendation_service.py
────────────────────────────────────
Hybrid recommendation engine combining:
    1. Semantic similarity  (FAISS cosine similarity)
    2. Ingredient overlap   (Jaccard coefficient)
    3. Cuisine / diet bonus (metadata matching)

Final score = α·semantic + β·ingredient_jaccard + γ·metadata_bonus
Default:       0.6         0.3                     0.1

The hybrid approach means "similar recipes" respects both the
semantic meaning of the dish AND its actual ingredient composition —
preventing cases where semantically close but ingredient-incompatible
recipes are recommended.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.app.core.config import get_settings
from src.app.core.logging import logger
from src.app.models.schemas import FilterParams, Recipe
from src.app.services.filter_service import FilterService
from src.app.services.vector_search_service import VectorSearchService


class RecommendationService:
    """
    Produces ranked recipe recommendations for a given source recipe or query.
    """

    # Hybrid scoring weights (must sum to 1.0)
    _W_SEMANTIC = 0.60
    _W_INGREDIENT = 0.30
    _W_METADATA = 0.10

    def __init__(
        self,
        vector_search: VectorSearchService,
        filter_service: FilterService,
    ) -> None:
        self._search = vector_search
        self._filter = filter_service
        self._top_k = get_settings().top_k_results

    # ── Public API ────────────────────────────────────────────────

    def recommend_similar(
        self,
        recipe_id: str,
        top_k: int = 8,
        filters: Optional[FilterParams] = None,
    ) -> List[Recipe]:
        """
        Return recipes similar to the given recipe.

        Steps:
            1. Fetch source recipe
            2. Embed its text representation
            3. FAISS search (exclude source)
            4. Hybrid re-ranking
            5. Apply filters
            6. Return top_k

        Args:
            recipe_id: ID of the source recipe.
            top_k:     Maximum number of recommendations.
            filters:   Optional post-filter parameters.

        Returns:
            Ranked list of Recipe objects.
        """
        source = self._search.get_recipe_by_id(recipe_id)
        if source is None:
            logger.warning(f"Recipe not found: {recipe_id}")
            return []

        query_text = self._recipe_to_query(source)
        candidates = self._search.search(
            query=query_text,
            top_k=top_k * 4,
            exclude_ids=[recipe_id],
        )

        scored = self._hybrid_rank(source, candidates)

        if filters:
            scored = self._filter.apply(scored, filters)

        return scored[:top_k]

    def recommend_by_ingredients(
        self,
        ingredients: List[str],
        top_k: int = 8,
        filters: Optional[FilterParams] = None,
    ) -> List[Recipe]:
        """
        Return recipes that maximise ingredient overlap with supplied list.

        Args:
            ingredients: Ingredients the user has.
            top_k:       Max results.
            filters:     Optional filters.

        Returns:
            Ranked recipe list.
        """
        query = ", ".join(ingredients)
        candidates = self._search.search(query=query, top_k=top_k * 4)

        # Re-rank purely by ingredient Jaccard
        have = {i.lower() for i in ingredients}
        scored: List[tuple] = []
        for recipe, sem_score in candidates:
            recipe_ings = {i.lower() for i in recipe.ingredients}
            jaccard = self._jaccard(have, recipe_ings)
            combined = self._W_SEMANTIC * sem_score + self._W_INGREDIENT * jaccard
            recipe.similarity_score = round(combined, 4)
            scored.append((recipe, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        recipes = [r for r, _ in scored]

        if filters:
            recipes = self._filter.apply(recipes, filters)

        return recipes[:top_k]

    # ── Hybrid ranking ────────────────────────────────────────────

    def _hybrid_rank(
        self,
        source: Recipe,
        candidates: List[tuple],
    ) -> List[Recipe]:
        """
        Re-rank candidates using the hybrid scoring formula.

        Args:
            source:     Source recipe.
            candidates: List of (Recipe, semantic_score) from FAISS.

        Returns:
            List of Recipe objects sorted by hybrid score.
        """
        source_ings = {i.lower() for i in source.ingredients}
        scored: List[tuple] = []

        for recipe, sem_score in candidates:
            # Ingredient Jaccard
            cand_ings = {i.lower() for i in recipe.ingredients}
            ing_score = self._jaccard(source_ings, cand_ings)

            # Metadata bonus
            meta_score = self._metadata_bonus(source, recipe)

            hybrid = (
                self._W_SEMANTIC * sem_score
                + self._W_INGREDIENT * ing_score
                + self._W_METADATA * meta_score
            )
            recipe.similarity_score = round(hybrid, 4)
            scored.append((recipe, hybrid))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [r for r, _ in scored]

    # ── Scoring helpers ───────────────────────────────────────────

    @staticmethod
    def _jaccard(set_a: set, set_b: set) -> float:
        """Jaccard similarity between two ingredient sets."""
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    @staticmethod
    def _metadata_bonus(source: Recipe, candidate: Recipe) -> float:
        """Bonus score for matching cuisine / diet tags / meal type."""
        bonus = 0.0
        if source.cuisine and candidate.cuisine:
            if source.cuisine.lower() == candidate.cuisine.lower():
                bonus += 0.5
        if source.meal_type and candidate.meal_type:
            if source.meal_type.lower() == candidate.meal_type.lower():
                bonus += 0.3
        if source.diet_tags and candidate.diet_tags:
            overlap = set(source.diet_tags) & set(candidate.diet_tags)
            bonus += 0.2 * (len(overlap) / max(len(source.diet_tags), 1))
        return min(bonus, 1.0)

    @staticmethod
    def _recipe_to_query(recipe: Recipe) -> str:
        """Build a search query from a recipe's key fields."""
        parts = [
            recipe.name,
            recipe.cuisine or "",
            recipe.meal_type or "",
            " ".join(recipe.diet_tags),
            " ".join(recipe.ingredients[:10]),  # first 10 ingredients
        ]
        return " ".join(p for p in parts if p).strip()

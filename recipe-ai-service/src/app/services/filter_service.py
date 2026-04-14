"""
services/filter_service.py
──────────────────────────
Rule-based filtering engine for recipe search results.

Supports all filter dimensions:
    diet | cuisine | meal_type | time | difficulty | servings
    allergen exclusion | ingredient inclusion | max_calories

Filtering is applied AFTER semantic retrieval (post-filter pattern)
which keeps FAISS fast while ensuring correctness.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.app.core.logging import logger
from src.app.models.schemas import FilterParams, Recipe


class FilterService:
    """
    Applies structured filters to a list of Recipe objects.

    Usage:
        service = FilterService()
        filtered = service.apply(recipes, filter_params)
    """

    def apply(
        self,
        recipes: List[Recipe],
        params: FilterParams,
    ) -> List[Recipe]:
        """
        Filter a list of recipes by all active FilterParams fields.

        Args:
            recipes: Candidate recipes (from FAISS or full dataset).
            params:  FilterParams instance from the request.

        Returns:
            Filtered list of Recipe objects.
        """
        if not params:
            return recipes

        results = recipes
        applied: List[str] = []

        if params.diet:
            results, n = self._filter_diet(results, params.diet)
            applied.append(f"diet={params.diet} ({n} removed)")

        if params.cuisine:
            results, n = self._filter_cuisine(results, params.cuisine)
            applied.append(f"cuisine={params.cuisine} ({n} removed)")

        if params.meal_type:
            results, n = self._filter_meal_type(results, params.meal_type)
            applied.append(f"meal_type={params.meal_type} ({n} removed)")

        if params.max_time_min:
            results, n = self._filter_time(results, params.max_time_min)
            applied.append(f"max_time={params.max_time_min}min ({n} removed)")

        if params.difficulty:
            results, n = self._filter_difficulty(results, params.difficulty)
            applied.append(f"difficulty={params.difficulty} ({n} removed)")

        if params.servings:
            results, n = self._filter_servings(results, params.servings)
            applied.append(f"servings≥{params.servings} ({n} removed)")

        if params.allergens_exclude:
            results, n = self._filter_allergens(results, params.allergens_exclude)
            applied.append(f"allergens_exclude={params.allergens_exclude} ({n} removed)")

        if params.ingredients_include:
            results, n = self._filter_ingredients(results, params.ingredients_include)
            applied.append(f"ingredients_include={params.ingredients_include} ({n} removed)")

        if params.max_calories:
            results, n = self._filter_calories(results, params.max_calories)
            applied.append(f"max_calories={params.max_calories} ({n} removed)")

        if applied:
            logger.debug(f"Filters applied: {'; '.join(applied)}")

        return results

    def summarise_filters(self, params: FilterParams) -> Dict[str, Any]:
        """Return a dict of active filter fields (for API response)."""
        return {k: v for k, v in params.model_dump().items() if v is not None}

    # ── Individual filter methods ─────────────────────────────────

    def _filter_diet(
        self, recipes: List[Recipe], diet_tags: List[str]
    ) -> Tuple[List[Recipe], int]:
        """Keep recipes that carry ALL requested diet tags."""
        before = len(recipes)
        tags_lower = {t.lower() for t in diet_tags}
        filtered = [
            r for r in recipes
            if tags_lower.issubset({d.lower() for d in r.diet_tags})
        ]
        return filtered, before - len(filtered)

    def _filter_cuisine(
        self, recipes: List[Recipe], cuisine: str
    ) -> Tuple[List[Recipe], int]:
        before = len(recipes)
        cl = cuisine.lower()
        filtered = [
            r for r in recipes
            if r.cuisine and cl in r.cuisine.lower()
        ]
        return filtered, before - len(filtered)

    def _filter_meal_type(
        self, recipes: List[Recipe], meal_type: str
    ) -> Tuple[List[Recipe], int]:
        before = len(recipes)
        ml = meal_type.lower()
        filtered = [
            r for r in recipes
            if r.meal_type and ml in r.meal_type.lower()
        ]
        return filtered, before - len(filtered)

    def _filter_time(
        self, recipes: List[Recipe], max_min: int
    ) -> Tuple[List[Recipe], int]:
        """Keep recipes whose total_time_min ≤ max_min."""
        before = len(recipes)
        filtered = [
            r for r in recipes
            if r.total_time_min is None or r.total_time_min <= max_min
        ]
        return filtered, before - len(filtered)

    def _filter_difficulty(
        self, recipes: List[Recipe], difficulty: str
    ) -> Tuple[List[Recipe], int]:
        before = len(recipes)
        dl = difficulty.lower()
        filtered = [
            r for r in recipes
            if r.difficulty and r.difficulty.lower() == dl
        ]
        return filtered, before - len(filtered)

    def _filter_servings(
        self, recipes: List[Recipe], servings: int
    ) -> Tuple[List[Recipe], int]:
        """Keep recipes that serve at least `servings` people."""
        before = len(recipes)
        filtered = [
            r for r in recipes
            if r.servings is None or r.servings >= servings
        ]
        return filtered, before - len(filtered)

    def _filter_allergens(
        self, recipes: List[Recipe], allergens: List[str]
    ) -> Tuple[List[Recipe], int]:
        """Exclude recipes containing any of the listed allergens."""
        before = len(recipes)
        excl = {a.lower() for a in allergens}
        filtered = [
            r for r in recipes
            if not excl.intersection({a.lower() for a in r.allergens})
        ]
        return filtered, before - len(filtered)

    def _filter_ingredients(
        self, recipes: List[Recipe], must_have: List[str]
    ) -> Tuple[List[Recipe], int]:
        """Keep recipes that contain ALL required ingredients."""
        before = len(recipes)
        required = {i.lower() for i in must_have}
        filtered = [
            r for r in recipes
            if required.issubset(
                {ing.lower() for ing in r.ingredients}
            )
        ]
        return filtered, before - len(filtered)

    def _filter_calories(
        self, recipes: List[Recipe], max_cal: float
    ) -> Tuple[List[Recipe], int]:
        before = len(recipes)
        filtered = [
            r for r in recipes
            if r.nutrition is None
            or r.nutrition.calories is None
            or r.nutrition.calories <= max_cal
        ]
        return filtered, before - len(filtered)

    # ── Missing ingredient detection ──────────────────────────────

    def find_missing_ingredients(
        self,
        recipe: Recipe,
        user_ingredients: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Return ingredients in `recipe` that the user does not have.

        Args:
            recipe:           The target recipe.
            user_ingredients: What the user currently has.

        Returns:
            List of missing ingredient strings.
        """
        if not user_ingredients:
            return []
        have = {i.lower() for i in user_ingredients}
        return [
            ing for ing in recipe.ingredients
            if not any(h in ing.lower() or ing.lower() in h for h in have)
        ]

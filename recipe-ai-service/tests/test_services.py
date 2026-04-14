"""
tests/test_services.py
───────────────────────
Unit and integration tests for all AI services.

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short
"""

import json
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ════════════════════════════════════════════════════════════════
# FIXTURES
# ════════════════════════════════════════════════════════════════


SAMPLE_RECIPES = [
    {
        "id": "r001", "name": "Grilled Chicken", "name_ar": "دجاج مشوي",
        "description": "Juicy grilled chicken with herbs",
        "cuisine": "Mediterranean", "meal_type": "dinner",
        "diet_tags": ["gluten_free", "halal"], "allergens": [],
        "ingredients": ["chicken breast", "olive oil", "garlic", "lemon"],
        "total_time_min": 35, "servings": 4, "difficulty": "easy",
        "nutrition": {"calories": 320, "protein_g": 42, "carbs_g": 2, "fat_g": 14,
                      "fiber_g": 0, "sugar_g": 0, "sodium_mg": 380},
    },
    {
        "id": "r002", "name": "Vegan Buddha Bowl", "name_ar": "بودا بول نباتي",
        "description": "Healthy vegan bowl with quinoa and roasted vegetables",
        "cuisine": "American", "meal_type": "lunch",
        "diet_tags": ["vegan", "gluten_free"], "allergens": [],
        "ingredients": ["quinoa", "sweet potato", "chickpeas", "kale", "tahini"],
        "total_time_min": 40, "servings": 2, "difficulty": "easy",
        "nutrition": {"calories": 480, "protein_g": 18, "carbs_g": 72, "fat_g": 14,
                      "fiber_g": 14, "sugar_g": 8, "sodium_mg": 260},
    },
    {
        "id": "r003", "name": "Beef Lasagna",
        "description": "Classic Italian beef lasagna with béchamel sauce",
        "cuisine": "Italian", "meal_type": "dinner",
        "diet_tags": [], "allergens": ["gluten", "dairy", "eggs"],
        "ingredients": ["lasagna sheets", "ground beef", "tomato sauce",
                        "béchamel", "parmesan", "mozzarella"],
        "total_time_min": 90, "servings": 8, "difficulty": "hard",
        "nutrition": {"calories": 580, "protein_g": 32, "carbs_g": 45, "fat_g": 28,
                      "fiber_g": 3, "sugar_g": 6, "sodium_mg": 820},
    },
]


# ════════════════════════════════════════════════════════════════
# LANGUAGE UTILS
# ════════════════════════════════════════════════════════════════


class TestLanguageUtils:
    def test_detect_arabic(self):
        from src.app.utils.language_utils import detect_language
        assert detect_language("أريد وصفة دجاج") == "ar"

    def test_detect_english(self):
        from src.app.utils.language_utils import detect_language
        assert detect_language("show me chicken recipes") == "en"

    def test_detect_mixed(self):
        from src.app.utils.language_utils import detect_language
        result = detect_language("show me وصفات دجاج please")
        assert result in ("ar", "en", "mixed")

    def test_detect_empty(self):
        from src.app.utils.language_utils import detect_language
        assert detect_language("") == "unknown"

    def test_detect_numbers_only(self):
        from src.app.utils.language_utils import detect_language
        assert detect_language("12345 678") == "unknown"


# ════════════════════════════════════════════════════════════════
# INTENT SERVICE
# ════════════════════════════════════════════════════════════════


class TestIntentService:
    def test_preprocess_arabic(self):
        from src.app.services.intent_service import preprocess
        # Diacritics should be removed
        result = preprocess("مَرْحَباً")
        assert "َ" not in result
        assert "ْ" not in result

    def test_preprocess_lowercase(self):
        from src.app.services.intent_service import preprocess
        result = preprocess("HELLO World")
        assert result == "hello world"

    def test_preprocess_whitespace(self):
        from src.app.services.intent_service import preprocess
        result = preprocess("  hello   world  ")
        assert result == "hello world"

    def test_train_and_classify(self, tmp_path):
        """Train a mini model and verify classification works."""
        from src.app.core.config import get_settings
        from src.app.services.intent_service import IntentService

        # Override model path to tmp dir
        with patch.object(
            get_settings(), "intent_model_path",
            str(tmp_path / "test_model.pkl"),
            create=True,
        ):
            service = IntentService()
            service._model_path = tmp_path / "test_model.pkl"

            texts = [
                "show me vegan food", "I want gluten free meals",
                "vegetarian recipes please", "keto diet food",
                "recipe for 2 people", "cooking for six persons",
                "meal for one", "serves 4 people",
                "I'm allergic to nuts", "no dairy please",
                "egg free recipes", "shellfish allergy",
            ] * 5  # repeat for sufficient samples

            labels = (
                ["filter_diet"] * 4 +
                ["filter_servings"] * 4 +
                ["allergy_filter"] * 4
            ) * 5

            results = service.train(texts, labels, test_size=0.2)
            assert "accuracy" in results
            assert results["accuracy"] > 0.5  # basic sanity check

            intent, confidence, top = service.classify("I want vegan food")
            assert intent.value in ["filter_diet", "allergy_filter", "filter_servings"]
            assert 0.0 <= confidence <= 1.0
            assert len(top) > 0


# ════════════════════════════════════════════════════════════════
# FILTER SERVICE
# ════════════════════════════════════════════════════════════════


class TestFilterService:
    @pytest.fixture
    def service(self):
        from src.app.services.filter_service import FilterService
        return FilterService()

    @pytest.fixture
    def recipes(self):
        from src.app.models.schemas import Recipe
        return [Recipe(**r) for r in SAMPLE_RECIPES]

    def test_filter_diet_vegan(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(diet=["vegan"])
        result = service.apply(recipes, params)
        assert all("vegan" in r.diet_tags for r in result)

    def test_filter_diet_gluten_free(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(diet=["gluten_free"])
        result = service.apply(recipes, params)
        assert all("gluten_free" in r.diet_tags for r in result)

    def test_filter_time(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(max_time_min=40)
        result = service.apply(recipes, params)
        assert all(r.total_time_min <= 40 for r in result if r.total_time_min)

    def test_filter_difficulty(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(difficulty="easy")
        result = service.apply(recipes, params)
        assert all(r.difficulty == "easy" for r in result)

    def test_filter_allergens_exclude(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(allergens_exclude=["gluten"])
        result = service.apply(recipes, params)
        assert all("gluten" not in r.allergens for r in result)

    def test_filter_servings(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(servings=6)
        result = service.apply(recipes, params)
        assert all(r.servings >= 6 for r in result if r.servings)

    def test_filter_cuisine(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(cuisine="italian")
        result = service.apply(recipes, params)
        assert all("italian" in r.cuisine.lower() for r in result if r.cuisine)

    def test_filter_max_calories(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams(max_calories=400)
        result = service.apply(recipes, params)
        for r in result:
            if r.nutrition and r.nutrition.calories:
                assert r.nutrition.calories <= 400

    def test_no_filters_returns_all(self, service, recipes):
        from src.app.models.schemas import FilterParams
        params = FilterParams()
        result = service.apply(recipes, params)
        assert len(result) == len(recipes)

    def test_missing_ingredients(self, service, recipes):
        have = ["chicken breast", "garlic"]
        missing = service.find_missing_ingredients(recipes[0], have)
        assert "olive oil" in missing
        assert "lemon" in missing
        assert "chicken breast" not in missing

    def test_missing_ingredients_empty_pantry(self, service, recipes):
        missing = service.find_missing_ingredients(recipes[0], [])
        assert missing == []


# ════════════════════════════════════════════════════════════════
# NUTRITION SERVICE
# ════════════════════════════════════════════════════════════════


class TestNutritionService:
    @pytest.fixture
    def mock_search(self):
        from src.app.models.schemas import Recipe
        search = MagicMock()
        recipe = Recipe(**SAMPLE_RECIPES[0])
        search.search.return_value = [(recipe, 0.95)]
        search.get_recipe_by_id.return_value = recipe
        return search

    def test_get_nutrition_context_with_id(self, mock_search):
        from src.app.services.nutrition_service import NutritionService
        svc = NutritionService(mock_search)
        result = svc.get_nutrition_context("calories", recipe_id="r001")
        assert "recipes" in result
        assert "context_text" in result
        assert "nutrition_table" in result

    def test_get_nutrition_context_by_query(self, mock_search):
        from src.app.services.nutrition_service import NutritionService
        svc = NutritionService(mock_search)
        result = svc.get_nutrition_context("high protein recipes")
        assert len(result["recipes"]) > 0

    def test_highlight_calories(self, mock_search):
        from src.app.models.schemas import Recipe
        from src.app.services.nutrition_service import NutritionService
        svc = NutritionService(mock_search)
        recipe = Recipe(**SAMPLE_RECIPES[0])
        highlights = svc.extract_highlighted_nutrients(recipe, "how many calories")
        assert "calories" in highlights

    def test_highlight_protein(self, mock_search):
        from src.app.models.schemas import Recipe
        from src.app.services.nutrition_service import NutritionService
        svc = NutritionService(mock_search)
        recipe = Recipe(**SAMPLE_RECIPES[0])
        highlights = svc.extract_highlighted_nutrients(recipe, "protein content")
        assert "protein_g" in highlights


# ════════════════════════════════════════════════════════════════
# SCHEMAS
# ════════════════════════════════════════════════════════════════


class TestSchemas:
    def test_recipe_model(self):
        from src.app.models.schemas import Recipe
        r = Recipe(**SAMPLE_RECIPES[0])
        assert r.id == "r001"
        assert r.nutrition.calories == 320

    def test_filter_params_empty(self):
        from src.app.models.schemas import FilterParams
        params = FilterParams()
        assert params.diet is None
        assert params.cuisine is None

    def test_chat_request(self):
        from src.app.models.schemas import ChatRequest
        req = ChatRequest(message="show me vegan food")
        assert req.message == "show me vegan food"
        assert req.session_id is None

    def test_intent_label_enum(self):
        from src.app.models.schemas import IntentLabel
        assert IntentLabel.FILTER_DIET.value == "filter_diet"
        assert IntentLabel.GENERAL_CHAT.value == "general_chat"

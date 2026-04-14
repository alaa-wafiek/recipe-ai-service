"""
tests/test_api.py
──────────────────
Integration tests for all API endpoints.

Uses FastAPI's TestClient (synchronous) with mocked AI services
so tests run without loading real models.

Run with:
    pytest tests/test_api.py -v
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.app.models.schemas import (
    ChatResponse,
    IntentLabel,
    IntentResponse,
    Recipe,
    SearchResponse,
)

# ── Sample recipe for mocks ───────────────────────────────────────
MOCK_RECIPE = Recipe(
    id="r001",
    name="Grilled Chicken",
    name_ar="دجاج مشوي",
    cuisine="Mediterranean",
    meal_type="dinner",
    diet_tags=["gluten_free", "halal"],
    allergens=[],
    ingredients=["chicken breast", "olive oil", "garlic"],
    total_time_min=35,
    servings=4,
    difficulty="easy",
    similarity_score=0.92,
)

MOCK_CHAT_RESPONSE = ChatResponse(
    response="Here are some great recipes for you!",
    intent=IntentLabel.INGREDIENT_SEARCH,
    recipes=[MOCK_RECIPE],
    missing_ingredients=[],
    action_suggestions=[],
    session_id="test-session-123",
    language_detected="en",
    confidence=0.95,
)


@pytest.fixture
def client():
    """Create a test client with all AI services mocked."""
    mock_orchestrator = MagicMock()
    mock_orchestrator.process = MagicMock(return_value=MOCK_CHAT_RESPONSE)

    mock_intent = MagicMock()
    mock_intent.classify.return_value = (
        IntentLabel.INGREDIENT_SEARCH, 0.95,
        [{"intent": "ingredient_search", "confidence": 0.95}]
    )

    mock_search = MagicMock()
    mock_search.search.return_value = [(MOCK_RECIPE, 0.92)]
    mock_search.get_recipe_by_id.return_value = MOCK_RECIPE
    mock_search.recipes = [MOCK_RECIPE.model_dump()]
    mock_search._index = MagicMock(ntotal=100)

    mock_filter = MagicMock()
    mock_filter.apply.return_value = [MOCK_RECIPE]
    mock_filter.summarise_filters.return_value = {}

    mock_recommend = MagicMock()
    mock_recommend.recommend_similar.return_value = [MOCK_RECIPE]

    mock_nutrition = MagicMock()
    mock_nutrition.get_nutrition_context.return_value = {
        "recipes": [MOCK_RECIPE],
        "nutrition_table": "Calories: 320",
        "context_text": "test context",
    }
    mock_nutrition.extract_highlighted_nutrients.return_value = {"calories": 320}

    mock_gemini = MagicMock()

    import asyncio

    async def async_generate(*args, **kwargs):
        return "Here's the nutritional info you requested."

    mock_gemini.generate_response = async_generate
    mock_gemini.generate_action_suggestions.return_value = []

    # Patch the async process method
    async def async_process(req):
        return MOCK_CHAT_RESPONSE

    mock_orchestrator.process = async_process

    with patch("src.app.core.dependencies.get_chat_orchestrator", return_value=mock_orchestrator), \
         patch("src.app.core.dependencies.get_intent_service", return_value=mock_intent), \
         patch("src.app.core.dependencies.get_vector_search_service", return_value=mock_search), \
         patch("src.app.core.dependencies.get_filter_service", return_value=mock_filter), \
         patch("src.app.core.dependencies.get_recommendation_service", return_value=mock_recommend), \
         patch("src.app.core.dependencies.get_nutrition_service", return_value=mock_nutrition), \
         patch("src.app.core.dependencies.get_gemini_service", return_value=mock_gemini), \
         patch("src.app.core.dependencies.get_embedding_service", return_value=MagicMock(
             _model_name="test-model", _assert_loaded=lambda: None
         )):
        from src.app.main import create_app
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ════════════════════════════════════════════════════════════════
# HEALTH
# ════════════════════════════════════════════════════════════════


class TestHealth:
    def test_health_check_returns_200(self, client):
        response = client.get("/ai-service/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        response = client.get("/ai-service/health")
        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "services" in data


# ════════════════════════════════════════════════════════════════
# CHAT
# ════════════════════════════════════════════════════════════════


class TestChat:
    def test_chat_returns_200(self, client):
        response = client.post(
            "/ai-service/chat",
            json={"message": "show me chicken recipes"},
        )
        assert response.status_code == 200

    def test_chat_response_structure(self, client):
        response = client.post(
            "/ai-service/chat",
            json={"message": "show me chicken recipes"},
        )
        data = response.json()
        assert "response" in data
        assert "intent" in data
        assert "recipes" in data
        assert "missing_ingredients" in data
        assert "action_suggestions" in data

    def test_chat_arabic_message(self, client):
        response = client.post(
            "/ai-service/chat",
            json={"message": "أريد وصفات دجاج سهلة"},
        )
        assert response.status_code == 200

    def test_chat_with_filters(self, client):
        response = client.post(
            "/ai-service/chat",
            json={
                "message": "healthy dinner ideas",
                "filters": {
                    "diet": ["vegan"],
                    "max_time_min": 30,
                },
            },
        )
        assert response.status_code == 200

    def test_chat_with_session_id(self, client):
        response = client.post(
            "/ai-service/chat",
            json={
                "message": "show me similar recipes",
                "session_id": "user-123-session",
                "context_recipe_id": "r001",
            },
        )
        assert response.status_code == 200

    def test_chat_empty_message_rejected(self, client):
        response = client.post(
            "/ai-service/chat",
            json={"message": ""},
        )
        assert response.status_code == 422  # Pydantic validation error

    def test_intent_endpoint(self, client):
        response = client.post(
            "/ai-service/chat/intent",
            json={"message": "I want vegan recipes"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "intent" in data
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0


# ════════════════════════════════════════════════════════════════
# SEARCH
# ════════════════════════════════════════════════════════════════


class TestSearch:
    def test_search_returns_200(self, client):
        response = client.post(
            "/ai-service/search",
            json={"query": "chicken with lemon"},
        )
        assert response.status_code == 200

    def test_search_response_structure(self, client):
        response = client.post(
            "/ai-service/search",
            json={"query": "chicken"},
        )
        data = response.json()
        assert "recipes" in data
        assert "total" in data
        assert isinstance(data["recipes"], list)

    def test_search_arabic_query(self, client):
        response = client.post(
            "/ai-service/search",
            json={"query": "وصفات دجاج"},
        )
        assert response.status_code == 200

    def test_search_with_filters(self, client):
        response = client.post(
            "/ai-service/search",
            json={
                "query": "pasta",
                "filters": {"cuisine": "Italian", "max_time_min": 45},
                "top_k": 5,
            },
        )
        assert response.status_code == 200


# ════════════════════════════════════════════════════════════════
# RECOMMEND
# ════════════════════════════════════════════════════════════════


class TestRecommend:
    def test_recommend_returns_200(self, client):
        response = client.post(
            "/ai-service/recommend",
            json={"recipe_id": "r001"},
        )
        assert response.status_code == 200

    def test_recommend_response_structure(self, client):
        response = client.post(
            "/ai-service/recommend",
            json={"recipe_id": "r001"},
        )
        data = response.json()
        assert "recommendations" in data
        assert isinstance(data["recommendations"], list)


# ════════════════════════════════════════════════════════════════
# NUTRITION
# ════════════════════════════════════════════════════════════════


class TestNutrition:
    def test_nutrition_returns_200(self, client):
        response = client.post(
            "/ai-service/nutrition",
            json={"question": "how many calories in grilled chicken"},
        )
        assert response.status_code == 200

    def test_nutrition_response_structure(self, client):
        response = client.post(
            "/ai-service/nutrition",
            json={"question": "protein content"},
        )
        data = response.json()
        assert "answer" in data

    def test_nutrition_arabic_question(self, client):
        response = client.post(
            "/ai-service/nutrition",
            json={"question": "كم سعرة حرارية في الدجاج المشوي"},
        )
        assert response.status_code == 200

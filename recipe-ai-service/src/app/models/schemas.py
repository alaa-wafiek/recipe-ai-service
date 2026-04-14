"""
models/schemas.py
─────────────────
All Pydantic v2 request / response schemas used across the API.
Strict typing ensures reliable .NET ↔ Python contract.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ════════════════════════════════════════════════════════════════
# ENUMS
# ════════════════════════════════════════════════════════════════


class IntentLabel(str, Enum):
    FILTER_SERVINGS = "filter_servings"
    RECOMMEND_SIMILAR = "recommend_similar"
    FILTER_DIET = "filter_diet"
    INGREDIENT_SEARCH = "ingredient_search"
    CART_ACTION = "cart_action"
    FILTER_MEAL = "filter_meal"
    FILTER_CUISINE = "filter_cuisine"
    FILTER_DIFFICULTY = "filter_difficulty"
    FILTER_TIME = "filter_time"
    NUTRITION_QUESTION = "nutrition_question"
    GENERAL_CHAT = "general_chat"
    ALLERGY_FILTER = "allergy_filter"


class DietType(str, Enum):
    VEGAN = "vegan"
    VEGETARIAN = "vegetarian"
    KETO = "keto"
    PALEO = "paleo"
    GLUTEN_FREE = "gluten_free"
    DAIRY_FREE = "dairy_free"
    HALAL = "halal"
    LOW_CARB = "low_carb"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


# ════════════════════════════════════════════════════════════════
# RECIPE MODEL
# ════════════════════════════════════════════════════════════════


class NutritionInfo(BaseModel):
    calories: Optional[float] = None
    protein_g: Optional[float] = None
    carbs_g: Optional[float] = None
    fat_g: Optional[float] = None
    fiber_g: Optional[float] = None
    sugar_g: Optional[float] = None
    sodium_mg: Optional[float] = None


class Recipe(BaseModel):
    id: str
    name: str
    name_ar: Optional[str] = None
    description: Optional[str] = None
    cuisine: Optional[str] = None
    meal_type: Optional[str] = None
    diet_tags: List[str] = Field(default_factory=list)
    allergens: List[str] = Field(default_factory=list)
    ingredients: List[str] = Field(default_factory=list)
    instructions: Optional[str] = None
    prep_time_min: Optional[int] = None
    cook_time_min: Optional[int] = None
    total_time_min: Optional[int] = None
    servings: Optional[int] = None
    difficulty: Optional[str] = None
    nutrition: Optional[NutritionInfo] = None
    image_url: Optional[str] = None
    similarity_score: Optional[float] = None


# ════════════════════════════════════════════════════════════════
# REQUEST MODELS
# ════════════════════════════════════════════════════════════════


class ChatRequest(BaseModel):
    """Primary endpoint consumed by the .NET backend."""

    message: str = Field(..., min_length=1, max_length=2000, description="User message (Arabic / English / mixed)")
    session_id: Optional[str] = Field(None, description="Conversation session ID for context")
    user_id: Optional[str] = Field(None, description="User identifier")
    language: Optional[str] = Field(None, description="Force language override: 'ar' | 'en'")
    filters: Optional["FilterParams"] = Field(None, description="Pre-applied filters from frontend")
    context_recipe_id: Optional[str] = Field(None, description="Recipe currently viewed by user")


class IntentRequest(BaseModel):
    message: str = Field(..., min_length=1)
    language: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=50)
    filters: Optional["FilterParams"] = None


class RecommendRequest(BaseModel):
    recipe_id: str
    top_k: int = Field(8, ge=1, le=20)
    filters: Optional["FilterParams"] = None


class FilterParams(BaseModel):
    diet: Optional[List[str]] = None
    cuisine: Optional[str] = None
    meal_type: Optional[str] = None
    max_time_min: Optional[int] = None
    difficulty: Optional[str] = None
    servings: Optional[int] = None
    allergens_exclude: Optional[List[str]] = None
    ingredients_include: Optional[List[str]] = None
    max_calories: Optional[float] = None


class FilterRequest(BaseModel):
    filters: FilterParams
    top_k: int = Field(10, ge=1, le=50)


class NutritionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    recipe_id: Optional[str] = None


# ════════════════════════════════════════════════════════════════
# RESPONSE MODELS
# ════════════════════════════════════════════════════════════════


class ActionSuggestion(BaseModel):
    label: str
    action: str
    payload: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    """Response shape expected by the .NET backend."""

    response: str = Field(..., description="Natural language response text")
    intent: IntentLabel
    recipes: List[Recipe] = Field(default_factory=list)
    missing_ingredients: List[str] = Field(default_factory=list)
    action_suggestions: List[ActionSuggestion] = Field(default_factory=list)
    session_id: Optional[str] = None
    language_detected: Optional[str] = None
    confidence: Optional[float] = None


class IntentResponse(BaseModel):
    intent: IntentLabel
    confidence: float
    top_intents: List[Dict[str, Any]] = Field(default_factory=list)


class SearchResponse(BaseModel):
    recipes: List[Recipe]
    total: int
    query_language: Optional[str] = None


class RecommendResponse(BaseModel):
    source_recipe: Optional[Recipe] = None
    recommendations: List[Recipe]


class FilterResponse(BaseModel):
    recipes: List[Recipe]
    total: int
    applied_filters: Dict[str, Any]


class NutritionResponse(BaseModel):
    answer: str
    recipe: Optional[Recipe] = None
    nutrients_highlighted: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    services: Dict[str, str]


# ── Forward reference resolution ────────────────────────────────
ChatRequest.model_rebuild()
SearchRequest.model_rebuild()
RecommendRequest.model_rebuild()

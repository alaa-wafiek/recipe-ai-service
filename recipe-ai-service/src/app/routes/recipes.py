"""
routes/recipes.py
──────────────────
Supporting recipe endpoints:
    POST /search      → semantic search
    POST /recommend   → recipe-to-recipe recommendations
    POST /filter      → structured filter query
    POST /nutrition   → nutrition question answering
    GET  /recipes/{id} → recipe detail
"""

from fastapi import APIRouter, Depends, HTTPException, status

from src.app.core.dependencies import (
    get_filter_service,
    get_gemini_service,
    get_nutrition_service,
    get_recommendation_service,
    get_vector_search_service,
)
from src.app.core.logging import logger
from src.app.models.schemas import (
    FilterRequest,
    FilterResponse,
    NutritionRequest,
    NutritionResponse,
    RecommendRequest,
    RecommendResponse,
    SearchRequest,
    SearchResponse,
)
from src.app.services.filter_service import FilterService
from src.app.services.gemini_service import GeminiService
from src.app.services.intent_service import IntentLabel
from src.app.services.nutrition_service import NutritionService
from src.app.services.recommendation_service import RecommendationService
from src.app.services.vector_search_service import VectorSearchService
from src.app.utils.language_utils import detect_language

router = APIRouter(tags=["Recipes"])


# ════════════════════════════════════════════════════════════════
# SEMANTIC SEARCH
# ════════════════════════════════════════════════════════════════


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Semantic recipe search",
    description="Search recipes using multilingual semantic similarity.",
)
async def search(
    request: SearchRequest,
    vector_search: VectorSearchService = Depends(get_vector_search_service),
    filter_service: FilterService = Depends(get_filter_service),
) -> SearchResponse:
    try:
        language = detect_language(request.query)
        results = vector_search.search(request.query, top_k=request.top_k * 2)
        recipes = [r for r, _ in results]

        if request.filters:
            recipes = filter_service.apply(recipes, request.filters)

        recipes = recipes[: request.top_k]

        return SearchResponse(
            recipes=recipes,
            total=len(recipes),
            query_language=language,
        )
    except Exception as exc:
        logger.exception(f"Search error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# ════════════════════════════════════════════════════════════════
# RECOMMENDATION
# ════════════════════════════════════════════════════════════════


@router.post(
    "/recommend",
    response_model=RecommendResponse,
    summary="Recipe-to-recipe recommendations",
    description="Get hybrid semantic + ingredient-based recommendations for a recipe.",
)
async def recommend(
    request: RecommendRequest,
    recommendation_service: RecommendationService = Depends(get_recommendation_service),
    vector_search: VectorSearchService = Depends(get_vector_search_service),
) -> RecommendResponse:
    try:
        source = vector_search.get_recipe_by_id(request.recipe_id)
        if not source:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Recipe '{request.recipe_id}' not found.",
            )

        recommendations = recommendation_service.recommend_similar(
            recipe_id=request.recipe_id,
            top_k=request.top_k,
            filters=request.filters,
        )

        return RecommendResponse(
            source_recipe=source,
            recommendations=recommendations,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(f"Recommendation error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# ════════════════════════════════════════════════════════════════
# FILTER
# ════════════════════════════════════════════════════════════════


@router.post(
    "/filter",
    response_model=FilterResponse,
    summary="Structured recipe filtering",
    description="Filter the full recipe dataset by diet, cuisine, time, allergens, etc.",
)
async def filter_recipes(
    request: FilterRequest,
    vector_search: VectorSearchService = Depends(get_vector_search_service),
    filter_service: FilterService = Depends(get_filter_service),
) -> FilterResponse:
    try:
        # Use all recipes as candidates for pure filter queries
        all_recipes_raw = vector_search.recipes
        from src.app.models.schemas import Recipe
        all_recipes = [Recipe(**r) for r in all_recipes_raw]

        filtered = filter_service.apply(all_recipes, request.filters)
        filtered = filtered[: request.top_k]

        return FilterResponse(
            recipes=filtered,
            total=len(filtered),
            applied_filters=filter_service.summarise_filters(request.filters),
        )
    except Exception as exc:
        logger.exception(f"Filter error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# ════════════════════════════════════════════════════════════════
# NUTRITION
# ════════════════════════════════════════════════════════════════


@router.post(
    "/nutrition",
    response_model=NutritionResponse,
    summary="Nutrition question answering",
    description=(
        "Answer a nutrition question grounded in the recipe dataset. "
        "Uses RAG-style retrieval + Gemini reasoning."
    ),
)
async def nutrition_qa(
    request: NutritionRequest,
    nutrition_service: NutritionService = Depends(get_nutrition_service),
    gemini_service: GeminiService = Depends(get_gemini_service),
) -> NutritionResponse:
    try:
        language = detect_language(request.question)
        context = nutrition_service.get_nutrition_context(
            question=request.question,
            recipe_id=request.recipe_id,
            top_k=5,
        )
        recipes = context["recipes"]

        answer = await gemini_service.generate_response(
            user_message=request.question,
            intent=IntentLabel.NUTRITION_QUESTION,
            recipes=recipes,
            language=language,
            extra_context=context["context_text"],
        )

        highlighted = {}
        if recipes:
            highlighted = nutrition_service.extract_highlighted_nutrients(
                recipes[0], request.question
            )

        return NutritionResponse(
            answer=answer,
            recipe=recipes[0] if recipes else None,
            nutrients_highlighted=highlighted,
        )
    except Exception as exc:
        logger.exception(f"Nutrition QA error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# ════════════════════════════════════════════════════════════════
# RECIPE DETAIL
# ════════════════════════════════════════════════════════════════


@router.get(
    "/recipes/{recipe_id}",
    summary="Get recipe by ID",
)
async def get_recipe(
    recipe_id: str,
    vector_search: VectorSearchService = Depends(get_vector_search_service),
):
    recipe = vector_search.get_recipe_by_id(recipe_id)
    if not recipe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recipe '{recipe_id}' not found.",
        )
    return recipe

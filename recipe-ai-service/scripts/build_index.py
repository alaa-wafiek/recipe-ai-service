"""
scripts/build_index.py
───────────────────────
Offline script: builds and persists the FAISS vector index.

Run ONCE after preparing your recipe dataset:
    python scripts/build_index.py --data data/recipes_raw.json

Prerequisites:
    - data/recipes_raw.json   (your preprocessed recipe dataset)
    - .env file with correct paths

Output:
    - data/faiss_index.bin    (FAISS index)
    - data/recipes.json       (cleaned recipe metadata)

Recipe JSON format expected (list of objects):
[
  {
    "id": "recipe_001",
    "name": "Grilled Chicken",
    "name_ar": "دجاج مشوي",
    "description": "Juicy grilled chicken with herbs",
    "cuisine": "Mediterranean",
    "meal_type": "dinner",
    "diet_tags": ["gluten_free", "halal"],
    "allergens": [],
    "ingredients": ["chicken breast", "olive oil", "garlic", "lemon"],
    "instructions": "...",
    "prep_time_min": 10,
    "cook_time_min": 25,
    "total_time_min": 35,
    "servings": 4,
    "difficulty": "easy",
    "nutrition": {
      "calories": 320,
      "protein_g": 42,
      "carbs_g": 2,
      "fat_g": 14,
      "fiber_g": 0,
      "sugar_g": 0,
      "sodium_mg": 380
    },
    "image_url": "https://..."
  },
  ...
]
"""

import argparse
import json
import sys
from pathlib import Path

# ── Make src importable when running from project root ────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.app.core.logging import logger, setup_logging
from src.app.services.embedding_service import EmbeddingService
from src.app.services.vector_search_service import VectorSearchService


def validate_recipe(recipe: dict, idx: int) -> bool:
    """Basic validation of a recipe dict."""
    required = ["id", "name"]
    for field in required:
        if field not in recipe or not recipe[field]:
            logger.warning(f"Recipe at index {idx} missing required field '{field}' — skipping")
            return False
    return True


def main(data_path: str, deduplicate: bool = True) -> None:
    setup_logging()

    data_file = Path(data_path)
    if not data_file.exists():
        logger.error(f"Dataset file not found: {data_file}")
        sys.exit(1)

    logger.info(f"Loading dataset from {data_file} …")
    with open(data_file, "r", encoding="utf-8") as f:
        raw_recipes = json.load(f)

    logger.info(f"Loaded {len(raw_recipes)} raw recipes")

    # ── Validation ────────────────────────────────────────────────
    recipes = [r for i, r in enumerate(raw_recipes) if validate_recipe(r, i)]
    logger.info(f"{len(recipes)} recipes passed validation")

    # ── Deduplication by ID ───────────────────────────────────────
    if deduplicate:
        seen_ids: set = set()
        deduped = []
        for r in recipes:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                deduped.append(r)
        if len(deduped) < len(recipes):
            logger.warning(f"Removed {len(recipes) - len(deduped)} duplicate IDs")
        recipes = deduped

    # ── Build index ───────────────────────────────────────────────
    logger.info("Initialising embedding model …")
    embedder = EmbeddingService()
    embedder.load()

    search_service = VectorSearchService(embedder)
    search_service.build_index(recipes)

    logger.info("=" * 50)
    logger.info(f"✓ Index built for {len(recipes)} recipes")
    logger.info(f"✓ FAISS index  → data/faiss_index.bin")
    logger.info(f"✓ Recipe data  → data/recipes.json")
    logger.info("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS recipe index")
    parser.add_argument(
        "--data",
        type=str,
        default="data/recipes_raw.json",
        help="Path to the raw recipes JSON file",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable deduplication by recipe ID",
    )
    args = parser.parse_args()
    main(args.data, deduplicate=not args.no_dedup)

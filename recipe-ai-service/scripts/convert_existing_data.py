"""
scripts/convert_existing_data.py
─────────────────────────────────
One-time conversion of your existing dataset artifacts
into the format expected by the Recipe AI Service.

Your files:
    recipe_dataframe.pkl         → data/recipes.json
    recipe_vector_index.faiss    → data/faiss_index.bin  (just copy)

Run from the project root:
    python scripts/convert_existing_data.py
"""

import ast
import json
import pickle
import shutil
from pathlib import Path

import pandas as pd

# ── Config — adjust these paths if needed ─────────────────────────
PKL_PATH   = "recipe_dataframe.pkl"          # your DataFrame pickle
FAISS_PATH = "recipe_vector_index.faiss"     # your FAISS index
CSV_PATH   = "processed_recipes.csv"         # fallback if pkl fails

OUT_JSON   = "data/recipes.json"
OUT_FAISS  = "data/faiss_index.bin"

# PDV → rough gram/mg conversions (daily values used as proxy)
# These are estimates; replace with real values if you have them.
FAT_DV_G        = 78.0    # total fat daily value in grams
SODIUM_DV_MG    = 2300.0  # sodium daily value in mg
PROTEIN_DV_G    = 50.0    # protein daily value in grams
CARBS_DV_G      = 275.0   # carbs daily value in grams
SAT_FAT_DV_G    = 20.0    # saturated fat daily value in grams
SUGAR_DV_G      = 50.0    # sugar daily value in grams


def pdv_to_grams(pdv: float, daily_value_g: float) -> float:
    """Convert percent daily value → grams (rounded to 1 decimal)."""
    return round((pdv / 100.0) * daily_value_g, 1)


def safe_parse_list(value) -> list:
    """
    Parse a stringified list like "['item1', 'item2']" → ['item1', 'item2'].
    Returns empty list on failure.
    """
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except Exception:
        # fallback: split by comma
        return [v.strip().strip("'\"") for v in value.strip("[]").split(",") if v.strip()]


def load_dataframe() -> pd.DataFrame:
    """Load DataFrame from pickle, fall back to CSV."""
    if Path(PKL_PATH).exists():
        print(f"Loading {PKL_PATH} …")
        with open(PKL_PATH, "rb") as f:
            df = pickle.load(f)
        print(f"Loaded {len(df):,} rows from pickle")
        return df

    if Path(CSV_PATH).exists():
        print(f"Pickle not found. Loading {CSV_PATH} …")
        df = pd.read_csv(CSV_PATH)
        print(f"Loaded {len(df):,} rows from CSV")
        return df

    raise FileNotFoundError(
        f"Neither {PKL_PATH} nor {CSV_PATH} found. "
        "Place your dataset file in the project root."
    )


def row_to_recipe(row: pd.Series) -> dict:
    """
    Convert one DataFrame row → recipe dict matching the schema
    expected by VectorSearchService and the Pydantic Recipe model.
    """
    # ── Ingredients ─────────────────────────────────────────────
    ingredients = safe_parse_list(row.get("ingredients_normalized") or row.get("ingredients", ""))

    # ── Diet tags ────────────────────────────────────────────────
    diet_raw = row.get("diet_type", "")
    diet_tags = safe_parse_list(diet_raw) if diet_raw else []

    # ── Allergens ────────────────────────────────────────────────
    allergy_raw = row.get("allergy_list", "")
    allergens = safe_parse_list(allergy_raw) if allergy_raw else []

    # ── Tags ─────────────────────────────────────────────────────
    tags_raw = row.get("tags", "")
    tags = safe_parse_list(tags_raw) if tags_raw else []

    # ── Steps / instructions ─────────────────────────────────────
    steps_raw = row.get("steps", "")
    steps_list = safe_parse_list(steps_raw)
    instructions = " ".join(steps_list) if isinstance(steps_list, list) else str(steps_raw)

    # ── Nutrition (PDV → real units) ─────────────────────────────
    calories      = float(row.get("calories", 0) or 0)
    protein_g     = pdv_to_grams(float(row.get("protein_pdv", 0) or 0), PROTEIN_DV_G)
    fat_g         = pdv_to_grams(float(row.get("total_fat_pdv", 0) or 0), FAT_DV_G)
    carbs_g       = pdv_to_grams(float(row.get("carbs_pdv", 0) or 0), CARBS_DV_G)
    sodium_mg     = pdv_to_grams(float(row.get("sodium_pdv", 0) or 0), SODIUM_DV_MG)
    sugar_g       = pdv_to_grams(float(row.get("sugar_pdv", 0) or 0), SUGAR_DV_G)
    sat_fat_g     = pdv_to_grams(float(row.get("saturated_fat_pdv", 0) or 0), SAT_FAT_DV_G)

    # ── Time ─────────────────────────────────────────────────────
    total_min = int(row.get("minutes", 0) or 0)
    # Cap unrealistic values (some recipes have 10000+ min in the dataset)
    if total_min > 1440:   # > 24 hours → store as-is but flag
        total_min = 1440

    return {
        "id": str(row["id"]),
        "name": str(row.get("name", "")),
        "name_ar": None,                        # Arabic names not in source data
        "description": str(row.get("description", "") or ""),
        "cuisine": str(row.get("cuisine_type", "") or ""),
        "meal_type": str(row.get("meal_type", "") or ""),
        "diet_tags": diet_tags,
        "allergens": allergens,
        "tags": tags,
        "ingredients": ingredients,
        "instructions": instructions[:2000],    # cap length for API responses
        "n_steps": int(row.get("n_steps", 0) or 0),
        "n_ingredients": int(row.get("n_ingredients", 0) or 0),
        "prep_time_min": None,
        "cook_time_min": None,
        "total_time_min": total_min,
        "servings": int(row.get("estimated_servings", 1) or 1),
        "difficulty": str(row.get("difficulty", "") or ""),
        "nutrition": {
            "calories":    round(calories, 1),
            "protein_g":   protein_g,
            "carbs_g":     carbs_g,
            "fat_g":       fat_g,
            "fiber_g":     None,                # not in source dataset
            "sugar_g":     sugar_g,
            "sodium_mg":   sodium_mg,
            "sat_fat_g":   sat_fat_g,
        },
        "image_url": None,
        "similarity_score": None,
    }


def copy_faiss_index() -> None:
    """Copy your FAISS index to the expected path."""
    src = Path(FAISS_PATH)
    dst = Path(OUT_FAISS)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        print(f"⚠️  FAISS index not found at {FAISS_PATH}")
        print("   You will need to rebuild it with: python scripts/build_index.py")
        return

    shutil.copy2(src, dst)
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"✓ FAISS index copied → {dst}  ({size_mb:.1f} MB)")


def convert_recipes(df: pd.DataFrame) -> None:
    """Convert DataFrame → recipes.json."""
    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)

    print(f"Converting {len(df):,} recipes …")
    recipes = []
    skipped = 0

    for i, (_, row) in enumerate(df.iterrows()):
        if i % 10000 == 0:
            print(f"  {i:,} / {len(df):,} …")
        try:
            recipes.append(row_to_recipe(row))
        except Exception as e:
            skipped += 1
            if skipped <= 5:    # show first 5 errors only
                print(f"  Warning: skipped row {i} — {e}")

    print(f"Writing {len(recipes):,} recipes to {OUT_JSON} …")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(recipes, f, ensure_ascii=False, indent=2)

    size_mb = Path(OUT_JSON).stat().st_size / (1024 * 1024)
    print(f"✓ recipes.json written ({size_mb:.1f} MB, {skipped} rows skipped)")


def validate_alignment(df: pd.DataFrame) -> None:
    """
    Check that the FAISS index row count matches the DataFrame row count.
    If they don't match, the index must be rebuilt.
    """
    faiss_path = Path(OUT_FAISS)
    if not faiss_path.exists():
        return

    try:
        import faiss
        index = faiss.read_index(str(faiss_path))
        n_index = index.ntotal
        n_df = len(df)

        if n_index == n_df:
            print(f"✓ Alignment check passed: {n_index:,} vectors = {n_df:,} recipes")
        else:
            print(f"⚠️  MISMATCH: FAISS has {n_index:,} vectors but DataFrame has {n_df:,} rows")
            print("   The index and recipes.json are out of sync.")
            print("   Run: python scripts/build_index.py --data data/recipes.json")
            print("   (This will rebuild the index from scratch — takes ~5-10 min)")
    except ImportError:
        print("   (Install faiss-cpu to run alignment check)")
    except Exception as e:
        print(f"   Alignment check error: {e}")


def main() -> None:
    print("=" * 55)
    print("  Recipe AI Service — Data Conversion")
    print("=" * 55)

    # 1. Load data
    df = load_dataframe()

    # 2. Quick preview
    print("\nSample row (first recipe):")
    print(f"  name:       {df.iloc[0]['name']}")
    print(f"  cuisine:    {df.iloc[0]['cuisine_type']}")
    print(f"  diet_type:  {df.iloc[0]['diet_type']}")
    print(f"  calories:   {df.iloc[0]['calories']}")
    print(f"  minutes:    {df.iloc[0]['minutes']}")
    print()

    # 3. Convert recipes
    convert_recipes(df)

    # 4. Copy FAISS index
    copy_faiss_index()

    # 5. Alignment check
    print("\nChecking FAISS ↔ JSON alignment …")
    validate_alignment(df)

    print("\n" + "=" * 55)
    print("  Done! Next steps:")
    print("=" * 55)
    print("  1. Train intent classifier:")
    print("     python scripts/train_intent_classifier.py")
    print()
    print("  2. Start the API:")
    print("     uvicorn src.app.main:app --reload")
    print()
    print("  3. Open docs:")
    print("     http://localhost:8000/ai-service/docs")
    print("=" * 55)


if __name__ == "__main__":
    main()

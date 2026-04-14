"""
scripts/train_intent_classifier.py
────────────────────────────────────
Offline script: trains and persists the intent classifier.

Run after preparing your labelled intent dataset:
    python scripts/train_intent_classifier.py --data data/intent_dataset.csv

Expected CSV format:
    text,intent
    "أريد وصفة دجاج سريعة",filter_time
    "show me vegan recipes",filter_diet
    "add this to my cart",cart_action
    ...

Outputs:
    data/intent_classifier.pkl   (sklearn Pipeline with calibrated SVC)

The 12 supported intent classes:
    filter_servings, recommend_similar, filter_diet, ingredient_search,
    cart_action, filter_meal, filter_cuisine, filter_difficulty,
    filter_time, nutrition_question, general_chat, allergy_filter
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.app.core.logging import logger, setup_logging
from src.app.services.intent_service import IntentService


VALID_INTENTS = {
    "filter_servings", "recommend_similar", "filter_diet", "ingredient_search",
    "cart_action", "filter_meal", "filter_cuisine", "filter_difficulty",
    "filter_time", "nutrition_question", "general_chat", "allergy_filter",
}


def load_dataset(data_path: str):
    """Load intent dataset from CSV or JSON."""
    path = Path(data_path)

    if path.suffix == ".csv":
        df = pd.read_csv(path)
        assert "text" in df.columns and "intent" in df.columns, \
            "CSV must have 'text' and 'intent' columns"
        texts = df["text"].tolist()
        labels = df["intent"].tolist()

    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        texts = [d["text"] for d in data]
        labels = [d["intent"] for d in data]

    else:
        raise ValueError(f"Unsupported format: {path.suffix}. Use .csv or .json")

    return texts, labels


def validate_labels(labels: list) -> None:
    """Ensure all labels are valid intent classes."""
    invalid = set(labels) - VALID_INTENTS
    if invalid:
        logger.warning(f"Unknown intent labels found: {invalid}")
        logger.warning("These samples will be excluded from training.")


def main(data_path: str, test_size: float = 0.15) -> None:
    setup_logging()

    logger.info(f"Loading intent dataset from {data_path} …")
    texts, labels = load_dataset(data_path)

    logger.info(f"Total samples: {len(texts)}")

    # ── Filter invalid labels ─────────────────────────────────────
    validate_labels(labels)
    pairs = [(t, l) for t, l in zip(texts, labels) if l in VALID_INTENTS]
    texts, labels = zip(*pairs) if pairs else ([], [])
    logger.info(f"Valid samples: {len(texts)}")

    # ── Class distribution ────────────────────────────────────────
    from collections import Counter
    dist = Counter(labels)
    logger.info("Class distribution:")
    for intent, count in sorted(dist.items(), key=lambda x: -x[1]):
        logger.info(f"  {intent:30s}: {count}")

    # ── Train ─────────────────────────────────────────────────────
    service = IntentService()
    results = service.train(list(texts), list(labels), test_size=test_size)

    logger.info("=" * 50)
    logger.info(f"✓ Training complete")
    logger.info(f"✓ Accuracy: {results['accuracy']:.4f}")
    logger.info(f"✓ Model saved → data/intent_classifier.pkl")
    logger.info("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train intent classifier")
    parser.add_argument(
        "--data",
        type=str,
        default="data/intent_dataset.csv",
        help="Path to labelled intent dataset (CSV or JSON)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Fraction of data for test evaluation (default: 0.15)",
    )
    args = parser.parse_args()
    main(args.data, args.test_size)

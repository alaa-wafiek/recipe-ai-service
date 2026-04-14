"""
scripts/generate_sample_data.py
────────────────────────────────
Generates sample recipe and intent datasets for development/testing.

Run once before building the index:
    python scripts/generate_sample_data.py

Creates:
    data/recipes_raw.json       (25 sample recipes)
    data/intent_dataset.csv     (intent training samples)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

SAMPLE_RECIPES = [
    {
        "id": "r001", "name": "Classic Margherita Pizza",
        "name_ar": "بيتزا مارغريتا الكلاسيكية",
        "description": "Traditional Italian pizza with tomato sauce, mozzarella, and fresh basil",
        "cuisine": "Italian", "meal_type": "dinner",
        "diet_tags": ["vegetarian"], "allergens": ["gluten", "dairy"],
        "ingredients": ["pizza dough", "tomato sauce", "mozzarella", "basil", "olive oil"],
        "instructions": "Preheat oven to 250°C. Spread sauce, add cheese, bake 12 min.",
        "prep_time_min": 20, "cook_time_min": 12, "total_time_min": 32,
        "servings": 4, "difficulty": "medium",
        "nutrition": {"calories": 285, "protein_g": 12, "carbs_g": 38, "fat_g": 10,
                      "fiber_g": 2, "sugar_g": 4, "sodium_mg": 520},
        "image_url": "https://example.com/margherita.jpg"
    },
    {
        "id": "r002", "name": "Chicken Shawarma",
        "name_ar": "شاورما دجاج",
        "description": "Juicy marinated chicken with Middle Eastern spices, wrapped in flatbread",
        "cuisine": "Middle Eastern", "meal_type": "lunch",
        "diet_tags": ["halal"], "allergens": ["gluten"],
        "ingredients": ["chicken thighs", "yogurt", "cumin", "turmeric", "garlic",
                        "lemon", "flatbread", "tahini", "tomato", "parsley"],
        "instructions": "Marinate chicken overnight. Grill 20 min. Wrap with veggies.",
        "prep_time_min": 15, "cook_time_min": 25, "total_time_min": 40,
        "servings": 4, "difficulty": "medium",
        "nutrition": {"calories": 420, "protein_g": 38, "carbs_g": 28, "fat_g": 16,
                      "fiber_g": 3, "sugar_g": 2, "sodium_mg": 680},
        "image_url": "https://example.com/shawarma.jpg"
    },
    {
        "id": "r003", "name": "Avocado Toast",
        "name_ar": "توست الأفوكادو",
        "description": "Creamy avocado on toasted sourdough with poached egg",
        "cuisine": "American", "meal_type": "breakfast",
        "diet_tags": ["vegetarian"], "allergens": ["gluten", "eggs"],
        "ingredients": ["sourdough bread", "avocado", "eggs", "lemon juice",
                        "red pepper flakes", "salt", "olive oil"],
        "instructions": "Toast bread. Mash avocado with lemon. Top with poached egg.",
        "prep_time_min": 5, "cook_time_min": 10, "total_time_min": 15,
        "servings": 2, "difficulty": "easy",
        "nutrition": {"calories": 340, "protein_g": 14, "carbs_g": 30, "fat_g": 20,
                      "fiber_g": 7, "sugar_g": 2, "sodium_mg": 320},
        "image_url": "https://example.com/avo-toast.jpg"
    },
    {
        "id": "r004", "name": "Lentil Soup",
        "name_ar": "شوربة العدس",
        "description": "Hearty Egyptian-style red lentil soup with cumin and lemon",
        "cuisine": "Egyptian", "meal_type": "lunch",
        "diet_tags": ["vegan", "gluten_free", "halal"], "allergens": [],
        "ingredients": ["red lentils", "onion", "garlic", "cumin", "turmeric",
                        "tomato", "lemon juice", "olive oil", "salt"],
        "instructions": "Sauté onion. Add lentils and spices. Simmer 25 min. Blend.",
        "prep_time_min": 10, "cook_time_min": 30, "total_time_min": 40,
        "servings": 6, "difficulty": "easy",
        "nutrition": {"calories": 210, "protein_g": 13, "carbs_g": 35, "fat_g": 4,
                      "fiber_g": 11, "sugar_g": 3, "sodium_mg": 280},
        "image_url": "https://example.com/lentil-soup.jpg"
    },
    {
        "id": "r005", "name": "Grilled Salmon",
        "name_ar": "سلمون مشوي",
        "description": "Pan-grilled salmon fillet with lemon herb butter",
        "cuisine": "Mediterranean", "meal_type": "dinner",
        "diet_tags": ["gluten_free", "keto"], "allergens": ["fish"],
        "ingredients": ["salmon fillet", "butter", "lemon", "dill",
                        "garlic", "salt", "black pepper", "olive oil"],
        "instructions": "Season salmon. Sear 4 min each side. Finish with herb butter.",
        "prep_time_min": 5, "cook_time_min": 12, "total_time_min": 17,
        "servings": 2, "difficulty": "easy",
        "nutrition": {"calories": 380, "protein_g": 42, "carbs_g": 1, "fat_g": 22,
                      "fiber_g": 0, "sugar_g": 0, "sodium_mg": 380},
        "image_url": "https://example.com/salmon.jpg"
    },
    {
        "id": "r006", "name": "Vegetable Stir Fry",
        "name_ar": "خضار مقلية",
        "description": "Quick and colourful Asian-style vegetable stir fry with soy sauce",
        "cuisine": "Asian", "meal_type": "dinner",
        "diet_tags": ["vegan", "low_carb"], "allergens": ["soy"],
        "ingredients": ["broccoli", "bell pepper", "snap peas", "carrot", "garlic",
                        "ginger", "soy sauce", "sesame oil", "cornstarch"],
        "instructions": "Heat wok. Stir fry vegetables 5 min. Add sauce and toss.",
        "prep_time_min": 10, "cook_time_min": 10, "total_time_min": 20,
        "servings": 3, "difficulty": "easy",
        "nutrition": {"calories": 165, "protein_g": 6, "carbs_g": 22, "fat_g": 6,
                      "fiber_g": 6, "sugar_g": 8, "sodium_mg": 620},
        "image_url": "https://example.com/stirfry.jpg"
    },
    {
        "id": "r007", "name": "Beef Kofta",
        "name_ar": "كفتة اللحم",
        "description": "Spiced ground beef skewers grilled to perfection",
        "cuisine": "Middle Eastern", "meal_type": "dinner",
        "diet_tags": ["halal", "gluten_free"], "allergens": [],
        "ingredients": ["ground beef", "onion", "parsley", "cumin", "coriander",
                        "cinnamon", "salt", "black pepper", "chili flakes"],
        "instructions": "Mix ingredients. Form onto skewers. Grill 12-15 min.",
        "prep_time_min": 15, "cook_time_min": 15, "total_time_min": 30,
        "servings": 4, "difficulty": "medium",
        "nutrition": {"calories": 320, "protein_g": 28, "carbs_g": 4, "fat_g": 20,
                      "fiber_g": 1, "sugar_g": 1, "sodium_mg": 440},
        "image_url": "https://example.com/kofta.jpg"
    },
    {
        "id": "r008", "name": "Greek Salad",
        "name_ar": "سلطة يونانية",
        "description": "Fresh Mediterranean salad with feta, olives, and oregano dressing",
        "cuisine": "Greek", "meal_type": "lunch",
        "diet_tags": ["vegetarian", "gluten_free", "keto"], "allergens": ["dairy"],
        "ingredients": ["cucumber", "tomato", "red onion", "kalamata olives",
                        "feta cheese", "olive oil", "red wine vinegar", "oregano"],
        "instructions": "Chop vegetables. Combine. Dress with olive oil and vinegar.",
        "prep_time_min": 10, "cook_time_min": 0, "total_time_min": 10,
        "servings": 4, "difficulty": "easy",
        "nutrition": {"calories": 210, "protein_g": 7, "carbs_g": 10, "fat_g": 17,
                      "fiber_g": 3, "sugar_g": 5, "sodium_mg": 560},
        "image_url": "https://example.com/greek-salad.jpg"
    },
    {
        "id": "r009", "name": "Chocolate Lava Cake",
        "name_ar": "كيك الشوكولاتة بالقلب السائل",
        "description": "Warm chocolate cake with molten center — perfect dessert",
        "cuisine": "French", "meal_type": "dessert",
        "diet_tags": ["vegetarian"], "allergens": ["gluten", "dairy", "eggs"],
        "ingredients": ["dark chocolate", "butter", "eggs", "sugar",
                        "flour", "vanilla extract", "salt"],
        "instructions": "Melt chocolate. Mix with eggs. Bake at 200°C for 12 min.",
        "prep_time_min": 15, "cook_time_min": 12, "total_time_min": 27,
        "servings": 4, "difficulty": "hard",
        "nutrition": {"calories": 450, "protein_g": 8, "carbs_g": 48, "fat_g": 28,
                      "fiber_g": 3, "sugar_g": 32, "sodium_mg": 180},
        "image_url": "https://example.com/lava-cake.jpg"
    },
    {
        "id": "r010", "name": "Hummus",
        "name_ar": "حمص",
        "description": "Creamy Lebanese hummus with tahini, lemon and olive oil",
        "cuisine": "Lebanese", "meal_type": "snack",
        "diet_tags": ["vegan", "gluten_free", "halal"], "allergens": ["sesame"],
        "ingredients": ["chickpeas", "tahini", "lemon juice", "garlic",
                        "olive oil", "cumin", "salt", "paprika"],
        "instructions": "Blend chickpeas with tahini, lemon, garlic until smooth.",
        "prep_time_min": 10, "cook_time_min": 0, "total_time_min": 10,
        "servings": 6, "difficulty": "easy",
        "nutrition": {"calories": 165, "protein_g": 8, "carbs_g": 18, "fat_g": 8,
                      "fiber_g": 5, "sugar_g": 2, "sodium_mg": 210},
        "image_url": "https://example.com/hummus.jpg"
    },
]

SAMPLE_INTENTS = [
    # filter_diet
    {"text": "show me vegan recipes please", "intent": "filter_diet"},
    {"text": "I want keto-friendly meals", "intent": "filter_diet"},
    {"text": "أريد وصفات نباتية", "intent": "filter_diet"},
    {"text": "وصفات كيتو دايت", "intent": "filter_diet"},
    {"text": "gluten free dinner ideas", "intent": "filter_diet"},
    # filter_time
    {"text": "recipes under 30 minutes", "intent": "filter_time"},
    {"text": "quick meals under 20 min", "intent": "filter_time"},
    {"text": "وصفات سريعة أقل من 30 دقيقة", "intent": "filter_time"},
    {"text": "what can I cook in 15 minutes", "intent": "filter_time"},
    {"text": "fast dinner ideas for tonight", "intent": "filter_time"},
    # ingredient_search
    {"text": "recipes with chicken and lemon", "intent": "ingredient_search"},
    {"text": "what can I make with eggs and cheese", "intent": "ingredient_search"},
    {"text": "وصفات بالدجاج والثوم", "intent": "ingredient_search"},
    {"text": "I have tomatoes and pasta what can I cook", "intent": "ingredient_search"},
    {"text": "recipes using avocado", "intent": "ingredient_search"},
    # recommend_similar
    {"text": "show me similar recipes to this one", "intent": "recommend_similar"},
    {"text": "I liked that, what else is similar", "intent": "recommend_similar"},
    {"text": "اقترح علي وصفات مشابهة", "intent": "recommend_similar"},
    {"text": "more recipes like the chicken shawarma", "intent": "recommend_similar"},
    {"text": "find me something similar", "intent": "recommend_similar"},
    # nutrition_question
    {"text": "how many calories in this recipe", "intent": "nutrition_question"},
    {"text": "what is the protein content", "intent": "nutrition_question"},
    {"text": "كم سعرة حرارية في هذه الوصفة", "intent": "nutrition_question"},
    {"text": "is this recipe high in carbs", "intent": "nutrition_question"},
    {"text": "how much fat does the pizza have", "intent": "nutrition_question"},
    # cart_action
    {"text": "add this recipe to my cart", "intent": "cart_action"},
    {"text": "remove it from my list", "intent": "cart_action"},
    {"text": "أضف هذا للسلة", "intent": "cart_action"},
    {"text": "add the ingredients to shopping list", "intent": "cart_action"},
    {"text": "save this recipe", "intent": "cart_action"},
    # filter_cuisine
    {"text": "show me Italian recipes", "intent": "filter_cuisine"},
    {"text": "I want Lebanese food", "intent": "filter_cuisine"},
    {"text": "أريد وصفات مصرية", "intent": "filter_cuisine"},
    {"text": "find me Mexican dishes", "intent": "filter_cuisine"},
    {"text": "Asian cuisine recipes", "intent": "filter_cuisine"},
    # filter_meal
    {"text": "breakfast ideas please", "intent": "filter_meal"},
    {"text": "what should I make for dinner", "intent": "filter_meal"},
    {"text": "وصفات فطور صباحي", "intent": "filter_meal"},
    {"text": "show me lunch recipes", "intent": "filter_meal"},
    {"text": "dessert recipes for tonight", "intent": "filter_meal"},
    # filter_difficulty
    {"text": "easy recipes for beginners", "intent": "filter_difficulty"},
    {"text": "simple cooking for kids", "intent": "filter_difficulty"},
    {"text": "وصفات سهلة للمبتدئين", "intent": "filter_difficulty"},
    {"text": "I want a challenging recipe", "intent": "filter_difficulty"},
    {"text": "hard recipes to impress guests", "intent": "filter_difficulty"},
    # filter_servings
    {"text": "recipe for 2 people", "intent": "filter_servings"},
    {"text": "cooking for a family of 6", "intent": "filter_servings"},
    {"text": "وصفة لشخصين فقط", "intent": "filter_servings"},
    {"text": "I need a recipe that serves 8", "intent": "filter_servings"},
    {"text": "meal for one person", "intent": "filter_servings"},
    # allergy_filter
    {"text": "I'm allergic to nuts show me safe recipes", "intent": "allergy_filter"},
    {"text": "no dairy please I'm lactose intolerant", "intent": "allergy_filter"},
    {"text": "لدي حساسية من المكسرات", "intent": "allergy_filter"},
    {"text": "egg free recipes", "intent": "allergy_filter"},
    {"text": "shellfish allergy what can I eat", "intent": "allergy_filter"},
    # general_chat
    {"text": "hello how are you", "intent": "general_chat"},
    {"text": "what's a good recipe for Ramadan", "intent": "general_chat"},
    {"text": "مرحبا", "intent": "general_chat"},
    {"text": "I love cooking what do you recommend", "intent": "general_chat"},
    {"text": "tell me about Mediterranean cuisine", "intent": "general_chat"},
]


def main():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # Save recipes
    recipes_path = data_dir / "recipes_raw.json"
    with open(recipes_path, "w", encoding="utf-8") as f:
        json.dump(SAMPLE_RECIPES, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved {len(SAMPLE_RECIPES)} sample recipes → {recipes_path}")

    # Save intent dataset
    import csv
    intents_path = data_dir / "intent_dataset.csv"
    with open(intents_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "intent"])
        writer.writeheader()
        writer.writerows(SAMPLE_INTENTS)
    print(f"✓ Saved {len(SAMPLE_INTENTS)} intent samples → {intents_path}")

    print("\nNext steps:")
    print("  1. Replace data/recipes_raw.json with your full dataset")
    print("  2. Run: python scripts/build_index.py")
    print("  3. Run: python scripts/train_intent_classifier.py")
    print("  4. Run: uvicorn src.app.main:app --reload")


if __name__ == "__main__":
    main()

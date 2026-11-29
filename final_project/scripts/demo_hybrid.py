import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recommend_v1 import load
from fridge_app.recommend_v2 import recommend
from fridge_app.hybrid import HybridRecommender

recipes = load(
    ROOT / "data/processed_v2/train.jsonl"
)

engine = HybridRecommender(recipes)

inventories = [
    ["egg", "tomato", "onion", "salt", "olive oil"],
    ["chicken breast", "garlic", "rice", "carrot"],
    ["banana", "milk", "egg", "flour"],
    ["potato", "onion", "butter", "cheese"]
]

output = []

for inventory in inventories:

    print("\n" + "=" * 65)
    print("AVAILABLE:", ", ".join(inventory))

    predictions = engine.predict_ingredients(
        inventory, k=5
    )

    print("\nVAE PREDICTED COMPLEMENTARY INGREDIENTS:")

    for item in predictions:
        print(
            item["ingredient"],
            item["model_score"]
        )

    baseline = recommend(
        recipes, inventory,
        max_minutes=45, k=5
    )

    hybrid = engine.recommend(
        inventory,
        max_minutes=45,
        k=5,
        alpha=0.25
    )

    for label, results in [
        ("BASELINE V2", baseline),
        ("HYBRID V3", hybrid)
    ]:

        print("\n" + label)

        for i, r in enumerate(results, 1):

            print(f"\n{i}. {r['name']}")
            print("Time:", r["minutes"], "min")
            print("Coverage:", f"{r['coverage']:.1%}")
            print("Missing:", ", ".join(r["missing"]))

    output.append({
        "inventory": inventory,
        "predictions": predictions,
        "baseline": baseline,
        "hybrid": hybrid
    })

with (ROOT / "results/hybrid_demo.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recommend_v1 import load
from fridge_app.recommend_v1 import recommend as recommend_v1
from fridge_app.recommend_v2 import recommend as recommend_v2

original = load(ROOT / "data/processed/train.jsonl")
cleaned = load(ROOT / "data/processed_v2/train.jsonl")

inventory = ["egg", "tomato", "onion", "salt", "olive oil"]

experiments = [
    ("V1 Original Baseline", recommend_v1, original),
    ("V2 Improved Baseline", recommend_v2, cleaned)
]

output = {}

print("INVENTORY:", ", ".join(inventory))

for name, model, recipes in experiments:
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    results = model(recipes, inventory, max_minutes=30, k=5)
    output[name] = results

    for i, recipe in enumerate(results, 1):
        utilization = (
            len(recipe["matched"]) / len(set(inventory))
        )

        print(f"\n{i}. {recipe['name']}")
        print("Category:", recipe["category"])
        print("Time:", recipe["minutes"], "minutes")
        print("Coverage:", f"{recipe['coverage']:.1%}")
        print("Utilization:", f"{utilization:.1%}")
        print("Matched:", ", ".join(recipe["matched"]))
        print("Missing:", ", ".join(recipe["missing"]))
        print("Score:", round(recipe["score"], 4))

    if results:
        print("\nAverage coverage:",
              round(sum(r["coverage"] for r in results)
                    / len(results), 4))

        print("Average inventory utilization:",
              round(sum(len(r["matched"]) / len(set(inventory))
                        for r in results) / len(results), 4))

        print("Average missing ingredients:",
              round(sum(len(r["missing"]) for r in results)
                    / len(results), 4))

with (ROOT / "results/baseline_comparison.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

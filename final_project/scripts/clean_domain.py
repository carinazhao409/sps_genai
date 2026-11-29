import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed"
TARGET = ROOT / "data/processed_v2"
TARGET.mkdir(parents=True, exist_ok=True)

EXCLUDED_CATEGORIES = {
    "bath/beauty",
    "household cleaner"
}

NON_FOOD_PATTERN = re.compile(
    r"\b(body scrub|skin toning|skin type|"
    r"face mask|facial cleanser|bath salts|"
    r"laundry detergent|household cleaner|"
    r"massage oil|lip balm|shampoo|"
    r"play dough|playdough|air freshener)\b",
    re.IGNORECASE
)

def rejection_reason(recipe):
    category = str(recipe.get("category", "")).lower()
    name = recipe.get("name", "")
    ingredients = recipe.get("ingredients", [])
    keywords = recipe.get("keywords") or []

    if category.strip() in EXCLUDED_CATEGORIES:
        return "non_food_category"

    if NON_FOOD_PATTERN.search(name):
        return "non_food_title"

    if any(str(k).lower() == "homeopathy/remedies"
           for k in keywords):
        return "non_food_keyword"

    if len(set(ingredients)) < 2:
        return "insufficient_ingredients"

    if not recipe.get("steps"):
        return "missing_instructions"

    return None

summary = {}

for split in ["train", "validation", "test"]:
    counts = Counter()

    with (SOURCE / f"{split}.jsonl").open(
        encoding="utf-8"
    ) as source, (TARGET / f"{split}.jsonl").open(
        "w", encoding="utf-8"
    ) as target:

        for line in source:
            recipe = json.loads(line)
            counts["original"] += 1

            reason = rejection_reason(recipe)

            if reason:
                counts[reason] += 1
                counts["removed"] += 1
                continue

            target.write(
                json.dumps(recipe, ensure_ascii=False) + "\n"
            )
            counts["retained"] += 1

    summary[split] = dict(counts)

summary["total_retained"] = sum(
    summary[s]["retained"]
    for s in ["train", "validation", "test"]
)

summary["total_removed"] = sum(
    summary[s].get("removed", 0)
    for s in ["train", "validation", "test"]
)

with (TARGET / "summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))

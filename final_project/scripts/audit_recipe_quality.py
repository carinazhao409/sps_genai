import sys
import json
from pathlib import Path
from collections import Counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.ingredients import parse_list

DATA = ROOT / "data/processed_v2"
TARGET = ROOT / "data/deployment"
TARGET.mkdir(parents=True, exist_ok=True)

splits = ["train", "validation", "test"]
records = {}

for split in splits:
    with (DATA / f"{split}.jsonl").open(
        encoding="utf-8"
    ) as f:
        records[split] = [
            json.loads(line) for line in f
        ]

selected_ids = {
    int(r["id"])
    for rows in records.values()
    for r in rows
}

quality = {}

columns = [
    "RecipeId",
    "RecipeIngredientParts",
    "RecipeIngredientQuantities"
]

for chunk in pd.read_csv(
    ROOT / "data/raw/recipes.csv",
    usecols=columns,
    chunksize=5000
):

    selected = chunk[
        chunk["RecipeId"].isin(selected_ids)
    ]

    for _, row in selected.iterrows():

        ingredients = parse_list(
            row["RecipeIngredientParts"]
        )

        quantities = parse_list(
            row["RecipeIngredientQuantities"]
        )

        if not ingredients or not quantities:
            status = "unavailable"

        elif len(ingredients) != len(quantities):
            status = "count_mismatch"

        elif any(
            not isinstance(q, str) or not q.strip()
            for q in quantities
        ):
            status = "missing_quantity"

        else:
            status = "count_consistent"

        quality[int(row["RecipeId"])] = {
            "status": status,
            "ingredient_count": len(ingredients),
            "quantity_count": len(quantities)
        }

summary = {}

for split, rows in records.items():

    counts = Counter()

    with (TARGET / f"{split}.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for recipe in rows:

            metadata = quality.get(
                int(recipe["id"]),
                {"status": "unavailable"}
            )

            recipe["data_quality"] = metadata

            counts[metadata["status"]] += 1

            f.write(
                json.dumps(
                    recipe,
                    ensure_ascii=False
                ) + "\n"
            )

    summary[split] = dict(counts)

    print(split, dict(counts))

with (ROOT / "results/recipe_quality_audit.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("Recipe quality audit completed.")

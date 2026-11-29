import sys
import json
import time
import random
import argparse
from pathlib import Path
from statistics import mean

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recommend_v1 import load
from fridge_app.hybrid import HybridRecommender

parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--split", default="validation",
                    choices=["validation", "test"])
parser.add_argument("--alpha", type=float, default=None)
args = parser.parse_args()

if args.split == "test" and args.alpha is None:
    parser.error("Specify the validation-selected --alpha")

torch.set_num_threads(4)

rng = random.Random(42)

data_dir = ROOT / "data/processed_v2"

catalog = load(data_dir / "train.jsonl")
held_out = load(data_dir / f"{args.split}.jsonl")

engine = HybridRecommender(catalog)

eligible = [
    r for r in held_out
    if len(set(r["ingredients"])) >= 4
]

sample = rng.sample(
    eligible,
    min(args.samples, len(eligible))
)

alphas = (
    [0.0, 0.10, 0.25, 0.50, 1.0]
    if args.split == "validation"
    else sorted(set([0.0, args.alpha, 1.0]))
)

metrics = {alpha: [] for alpha in alphas}

ingredient_precision = []
ingredient_recall = []

for n, recipe in enumerate(sample, 1):

    ingredients = sorted(set(recipe["ingredients"]))

    rng.shuffle(ingredients)

    hide_n = max(1, round(len(ingredients) * 0.3))

    hidden = set(ingredients[:hide_n])
    inventory = ingredients[hide_n:]

    predictions = engine.predict_ingredients(
        inventory, k=10
    )

    predicted = {
        p["ingredient"] for p in predictions
    }

    hits = len(hidden & predicted)

    ingredient_precision.append(hits / 10)
    ingredient_recall.append(hits / len(hidden))

    for alpha in alphas:

        start = time.perf_counter()

        results = engine.recommend(
            inventory,
            max_minutes=120,
            k=5,
            alpha=alpha
        )

        elapsed = time.perf_counter() - start

        relevant = sum(
            r["coverage"] >= 0.7
            and len(r["missing"]) <= 3
            for r in results
        )

        metrics[alpha].append({
            "precision_at_5": relevant / 5,
            "coverage": mean(
                [r["coverage"] for r in results]
            ) if results else 0,
            "utilization": mean(
                [r["utilization"] for r in results]
            ) if results else 0,
            "missing": mean(
                [len(r["missing"]) for r in results]
            ) if results else None,
            "returned": len(results),
            "latency_ms": elapsed * 1000
        })

    if n % 10 == 0:
        print(
            f"Evaluated {n}/{len(sample)} inventories",
            flush=True
        )

summary = []

for alpha, rows in metrics.items():

    record = {"alpha": alpha}

    for key in rows[0]:

        values = [
            r[key] for r in rows
            if r[key] is not None
        ]

        record[key] = (
            round(mean(values), 4)
            if values else None
        )

    summary.append(record)

best = max(
    summary,
    key=lambda r: (
        r["precision_at_5"],
        r["coverage"],
        -r["alpha"]
    )
)

output = {
    "split": args.split,
    "sample_size": len(sample),
    "ingredient_precision_at_10": mean(
        ingredient_precision
    ),
    "ingredient_recall_at_10": mean(
        ingredient_recall
    ),
    "recommendation_metrics": summary
}

if args.split == "validation":
    output["best_alpha"] = best["alpha"]

print(json.dumps(output, indent=2))

path = ROOT / f"results/evaluation_{args.split}.json"

with path.open("w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print("Results saved:", path)

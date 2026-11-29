import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "results/evaluation_validation.json").open(
    encoding="utf-8"
) as f:
    data = json.load(f)

rows = data["recommendation_metrics"]

alpha = [r["alpha"] for r in rows]

metrics = [
    ("precision_at_5", "Precision at 5"),
    ("coverage", "Mean Recipe Coverage"),
    ("utilization", "Inventory Utilization"),
    ("missing", "Mean Missing Ingredients")
]

for key, title in metrics:

    values = [r[key] for r in rows]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        [str(a) for a in alpha],
        values
    )

    plt.bar_label(bars, fmt="%.3f", padding=3)

    plt.xlabel("VAE Ranking Weight (Alpha)")
    plt.ylabel(title)
    plt.title(title + " by Hybrid Weight")

    plt.grid(axis="y", alpha=0.2)
    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        ROOT / f"results/evaluation_{key}.png",
        dpi=150
    )

    plt.close()

print("Evaluation charts saved.")

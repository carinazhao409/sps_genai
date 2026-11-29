from .ingredients import normalize
from .recommend_v1 import load

PANTRY_STAPLES = {
    "salt", "water", "pepper", "black pepper",
    "olive oil", "vegetable oil", "oil"
}

def recommend(recipes, inventory, max_minutes=60, k=5):
    available = {
        normalize(x)
        for x in inventory
        if x.strip()
    }

    if not available:
        return []

    main_inventory = available - PANTRY_STAPLES
    results = []

    for recipe in recipes:
        minutes = recipe.get("minutes")

        if minutes is None or minutes > max_minutes:
            continue

        required = set(recipe.get("ingredients", []))

        if len(required) < 2:
            continue

        matched = required & available
        missing = required - available

        if not matched:
            continue

        if main_inventory and not (matched & main_inventory):
            continue

        coverage = len(matched) / len(required)
        utilization = len(matched) / len(available)

        score = (
            0.7 * coverage
            + 0.3 * utilization
            - 0.05 * len(missing)
        )

        results.append({
            **recipe,
            "matched": sorted(matched),
            "missing": sorted(missing),
            "coverage": coverage,
            "utilization": utilization,
            "score": score
        })

    return sorted(
        results,
        key=lambda r: (
            -r["score"],
            -r["coverage"],
            r["minutes"],
            r["id"]
        )
    )[:k]

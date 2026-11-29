def filter_reliable_recipes(recipes, strict=False):

    if not strict:
        return recipes

    return [
        recipe for recipe in recipes
        if recipe.get(
            "data_quality", {}
        ).get("status") == "count_consistent"
    ]


def recipe_quality_warning(recipe):

    status = recipe.get(
        "data_quality", {}
    ).get("status", "unavailable")

    messages = {
        "count_consistent": (
            "Ingredient and quantity counts agree. "
            "Completeness is not independently verified."
        ),
        "count_mismatch": (
            "The source recipe may have missing "
            "ingredients or quantities. Review all "
            "instructions before cooking."
        ),
        "missing_quantity": (
            "Some ingredient quantities are missing "
            "from the original recipe."
        ),
        "unavailable": (
            "Ingredient consistency could not "
            "be verified."
        )
    }

    return messages.get(
        status, messages["unavailable"]
    )

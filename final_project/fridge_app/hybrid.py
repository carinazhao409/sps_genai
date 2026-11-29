from pathlib import Path

import torch
import torch.nn.functional as F

from .vae import RecipeVAE
from .ingredients import normalize
from .recommend_v2 import recommend as recommend_v2

ROOT = Path(__file__).resolve().parents[1]


class HybridRecommender:

    def __init__(self, recipes, checkpoint=None):

        self.recipes = recipes

        checkpoint = checkpoint or (
            ROOT / "models/recipe_vae.pth"
        )

        saved = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        self.vocabulary = saved["vocabulary"]

        self.index = {
            word: i
            for i, word in enumerate(self.vocabulary)
        }

        self.model = RecipeVAE(
            input_dim=saved["input_dim"],
            hidden_dim=saved["hidden_dim"],
            latent_dim=saved["latent_dim"]
        )

        self.model.load_state_dict(
            saved["model_state"]
        )

        self.model.eval()

        self.recipe_index = {
            recipe["id"]: i
            for i, recipe in enumerate(recipes)
        }

        embeddings = []

        with torch.no_grad():
            for start in range(0, len(recipes), 256):

                batch = recipes[start:start + 256]

                vectors = torch.stack([
                    self.vectorize(r["ingredients"])
                    for r in batch
                ])

                mu, _ = self.model.encode(vectors)

                embeddings.append(
                    F.normalize(mu, dim=1)
                )

        self.embeddings = torch.cat(
            embeddings, dim=0
        )

    def vectorize(self, ingredients):

        vector = torch.zeros(len(self.vocabulary))

        for ingredient in ingredients:
            word = normalize(ingredient)

            if word in self.index:
                vector[self.index[word]] = 1

        return vector

    @torch.no_grad()
    def predict_ingredients(self, inventory, k=10):

        x = self.vectorize(inventory).unsqueeze(0)

        if x.sum() == 0:
            return []

        probabilities = self.model.generate(x)[0]

        probabilities[x[0] > 0] = -1

        indices = torch.argsort(
            probabilities, descending=True
        )[:k]

        return [
            {
                "ingredient": self.vocabulary[i],
                "model_score": round(
                    float(probabilities[i]), 4
                )
            }
            for i in indices
            if probabilities[i] >= 0
        ]

    @torch.no_grad()
    def recommend(self, inventory, max_minutes=60,
                  k=5, alpha=0.25):

        candidates = recommend_v2(
            self.recipes,
            inventory,
            max_minutes=max_minutes,
            k=len(self.recipes)
        )

        if not candidates:
            return []

        x = self.vectorize(inventory).unsqueeze(0)

        if x.sum() == 0 or alpha == 0:
            return candidates[:k]

        mu, _ = self.model.encode(x)

        query = F.normalize(mu, dim=1)[0]

        similarities = self.embeddings @ query

        results = []

        for recipe in candidates:

            i = self.recipe_index[recipe["id"]]

            similarity = float(similarities[i])

            latent_score = (similarity + 1) / 2

            practical_score = recipe["score"]

            hybrid_score = (
                (1 - alpha) * practical_score
                + alpha * latent_score
            )

            results.append({
                **recipe,
                "latent_similarity": similarity,
                "hybrid_score": hybrid_score
            })

        results.sort(
            key=lambda r: (
                -r["hybrid_score"],
                -r["coverage"],
                r["id"]
            )
        )

        return results[:k]

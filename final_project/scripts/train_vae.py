import sys
import json
import random
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.vae import RecipeVAE
from fridge_app.recommend_v1 import load

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--vocab-size", type=int, default=1024)
args = parser.parse_args()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(4)

data_dir = ROOT / "data/processed_v2"
model_dir = ROOT / "models"
result_dir = ROOT / "results"

model_dir.mkdir(exist_ok=True)
result_dir.mkdir(exist_ok=True)

train = load(data_dir / "train.jsonl")
validation = load(data_dir / "validation.jsonl")

counts = Counter(
    ingredient
    for recipe in train
    for ingredient in set(recipe["ingredients"])
)

vocabulary = [
    ingredient
    for ingredient, _ in counts.most_common(args.vocab_size)
]

index = {
    ingredient: i
    for i, ingredient in enumerate(vocabulary)
}

def vectorize(recipes):
    matrix = np.zeros(
        (len(recipes), len(vocabulary)),
        dtype=np.float32
    )

    for i, recipe in enumerate(recipes):
        for ingredient in recipe["ingredients"]:
            if ingredient in index:
                matrix[i, index[ingredient]] = 1

    return torch.from_numpy(matrix)

x_train = vectorize(train)
x_val = vectorize(validation)

x_train = x_train[x_train.sum(dim=1) > 0]
x_val = x_val[x_val.sum(dim=1) > 0]

def mask_ingredients(x, generator=None):
    keep = torch.rand(
        x.shape, generator=generator
    ) > 0.3

    masked = x * keep

    empty = masked.sum(dim=1) == 0
    masked[empty] = x[empty]

    return masked

loader = DataLoader(
    TensorDataset(x_train),
    batch_size=args.batch_size,
    shuffle=True
)

model = RecipeVAE(input_dim=len(vocabulary))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

positive_weight = torch.tensor(10.0)

def loss_function(logits, target, mu, logvar):
    reconstruction = F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=positive_weight,
        reduction="none"
    ).sum(dim=1).mean()

    kl = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    ).mean()

    return reconstruction + 0.1 * kl

val_mask = mask_ingredients(
    x_val,
    torch.Generator().manual_seed(123)
)

history = []
best_loss = float("inf")

print("Device: CPU")
print("Training vectors:", tuple(x_train.shape))
print("Validation vectors:", tuple(x_val.shape))
print("Vocabulary size:", len(vocabulary))
print("Starting training...")

for epoch in range(1, args.epochs + 1):
    model.train()
    running_loss = 0.0

    for (batch,) in loader:
        masked = mask_ingredients(batch)

        optimizer.zero_grad()

        logits, mu, logvar = model(masked)
        loss = loss_function(logits, batch, mu, logvar)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(batch)

    train_loss = running_loss / len(x_train)

    model.eval()

    with torch.no_grad():
        mu, logvar = model.encode(val_mask)
        logits = model.decoder(mu)

        val_loss = loss_function(
            logits, x_val, mu, logvar
        ).item()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss
    })

    print(
        f"Epoch {epoch:02d}/{args.epochs} | "
        f"Train: {train_loss:.4f} | "
        f"Validation: {val_loss:.4f}",
        flush=True
    )

    if val_loss < best_loss:
        best_loss = val_loss

        torch.save({
            "model_state": model.state_dict(),
            "vocabulary": vocabulary,
            "input_dim": len(vocabulary),
            "hidden_dim": 256,
            "latent_dim": 32,
            "epoch": epoch,
            "validation_loss": val_loss
        }, model_dir / "recipe_vae.pth")

with (result_dir / "vae_training.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(history, f, indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.plot(
    [r["epoch"] for r in history],
    [r["train_loss"] for r in history],
    label="Training loss"
)
plt.plot(
    [r["epoch"] for r in history],
    [r["validation_loss"] for r in history],
    label="Validation loss"
)
plt.xlabel("Epoch")
plt.ylabel("Weighted VAE loss")
plt.title("Recipe VAE Training Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(result_dir / "vae_training.png", dpi=150)
plt.close()

print("\nBest validation loss:", best_loss)
print("Model saved:", model_dir / "recipe_vae.pth")
print("Training completed.")

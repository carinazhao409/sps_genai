import sys
import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.cnn import IngredientCNN
from fridge_app.augmentation import RandomBackground

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(4)

DATA = ROOT / "data/cnn"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    RandomBackground(probability=0.8),
    transforms.RandomRotation(25, fill=128),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.12, 0.12),
        scale=(0.75, 1.15),
        fill=128
    ),
    transforms.ColorJitter(
        brightness=0.35,
        contrast=0.30,
        saturation=0.20
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

train = datasets.ImageFolder(
    DATA / "train",
    transform=train_transform
)

validation = datasets.ImageFolder(
    DATA / "validation",
    transform=eval_transform
)

test = datasets.ImageFolder(
    DATA / "test",
    transform=eval_transform
)

assert train.classes == validation.classes
assert train.classes == test.classes

classes = train.classes

train_loader = DataLoader(
    train,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    validation,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0
)

model = IngredientCNN(len(classes))

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

criterion = nn.CrossEntropyLoss()

def evaluate(loader):
    model.eval()

    loss_sum = 0.0
    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:

            logits = model(images)
            loss = criterion(logits, labels)

            loss_sum += loss.item() * len(labels)

            actual.extend(labels.tolist())

            predicted.extend(
                logits.argmax(dim=1).tolist()
            )

    return (
        loss_sum / len(actual),
        accuracy_score(actual, predicted),
        actual,
        predicted
    )

history = []
best_accuracy = -1

checkpoint = MODELS / (
    "ingredient_cnn_v2_smoke.pth"
    if args.smoke else "ingredient_cnn_v2.pth"
)

print("Device: CPU")
print("Classes:", classes)
print("Training images:", len(train))
print("Validation images:", len(validation))
print("Test images:", len(test))

for epoch in range(1, args.epochs + 1):

    model.train()

    loss_sum = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(labels)

        correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total += len(labels)

    train_loss = loss_sum / total
    train_accuracy = correct / total

    val_loss, val_accuracy, _, _ = evaluate(
        val_loader
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy
    })

    print(
        f"Epoch {epoch:02d}/{args.epochs} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train accuracy: {train_accuracy:.2%} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val accuracy: {val_accuracy:.2%}",
        flush=True
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "model_state": model.state_dict(),
            "classes": classes,
            "image_size": 64,
            "epoch": epoch,
            "validation_accuracy": val_accuracy
        }, checkpoint)

if args.smoke:
    print("Smoke test completed.")
    sys.exit(0)

saved = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(saved["model_state"])

test_loss, test_accuracy, actual, predicted = (
    evaluate(test_loader)
)

macro_f1 = f1_score(
    actual, predicted,
    labels=list(range(len(classes))),
    average="macro",
    zero_division=0
)

report = classification_report(
    actual,
    predicted,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

results = {
    "best_epoch": saved["epoch"],
    "best_validation_accuracy": best_accuracy,
    "test_loss": test_loss,
    "test_accuracy": test_accuracy,
    "macro_f1": macro_f1,
    "classification_report": report,
    "history": history
}

with (RESULTS / "cnn_v2_evaluation.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(results, f, indent=2)

print("\nFINAL TEST RESULTS")
print("Best epoch:", saved["epoch"])
print("Test accuracy:", round(test_accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print(classification_report(
    actual, predicted,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))

# Training loss chart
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
plt.ylabel("Cross-entropy loss")
plt.title("CNN Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS / "cnn_v2_loss.png", dpi=150
)
plt.close()

# Accuracy chart
plt.figure(figsize=(8, 5))

plt.plot(
    [r["epoch"] for r in history],
    [r["train_accuracy"] for r in history],
    label="Training accuracy"
)

plt.plot(
    [r["epoch"] for r in history],
    [r["validation_accuracy"] for r in history],
    label="Validation accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Classification Accuracy")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS / "cnn_v2_accuracy.png", dpi=150
)
plt.close()

# Confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(classes)))
)

fig, ax = plt.subplots(figsize=(11, 9))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

ax.set_title("Ingredient CNN Confusion Matrix")
fig.tight_layout()

fig.savefig(
    RESULTS / "cnn_v2_confusion_matrix.png",
    dpi=150
)

plt.close(fig)

print("Model saved:", checkpoint)
print("CNN training and evaluation completed.")

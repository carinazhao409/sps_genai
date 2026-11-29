import json
import random
import shutil
import subprocess
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

SOURCE = Path(r"E:\AI_Cache\fruits360\source")
TARGET = ROOT / "data" / "cnn"

rng = random.Random(42)

CLASSES = {
    "apple": [
        "Apple Golden 1",
        "Apple Granny Smith 1",
        "Apple Red 1"
    ],
    "banana": ["Banana 1", "Banana 2"],
    "orange": ["Orange 1", "Orange 2"],
    "lemon": ["Lemon 1", "Lemon Meyer 1"],
    "tomato": [
        "Tomato 1", "Tomato 2",
        "Tomato Cherry Red 1"
    ],
    "potato": ["Potato Red 1", "Potato White 1"],
    "onion": ["Onion Red 1", "Onion White 1"],
    "carrot": ["Carrot 1"],
    "cucumber": ["Cucumber 1", "Cucumber 3"],
    "bell pepper": [
        "Pepper Green 1",
        "Pepper Red 1",
        "Pepper Yellow 1"
    ],
    "pear": ["Pear 1", "Pear 2"],
    "strawberry": ["Strawberry 1", "Strawberry 2"]
}

def get_images(split, folder):
    directory = SOURCE / split / folder

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    return sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

def copy_images(images, split, label):
    destination = TARGET / split / label
    destination.mkdir(parents=True, exist_ok=True)

    for i, image in enumerate(images):
        filename = f"{i:05d}{image.suffix.lower()}"
        shutil.copy2(image, destination / filename)

# Remove only previously generated CNN dataset.
if TARGET.exists():
    shutil.rmtree(TARGET)

summary = {}

for label, folders in sorted(CLASSES.items()):

    training = []
    validation = []
    testing = []

    train_quota = 500 // len(folders)
    test_quota = 150 // len(folders)

    for folder in folders:

        images = get_images("Training", folder)
        test_images = get_images("Test", folder)

        rng.shuffle(images)
        rng.shuffle(test_images)

        images = images[:train_quota]

        split_index = int(len(images) * 0.8)

        training.extend(images[:split_index])
        validation.extend(images[split_index:])

        testing.extend(test_images[:test_quota])

    copy_images(training, "train", label)
    copy_images(validation, "validation", label)
    copy_images(testing, "test", label)

    summary[label] = {
        "train": len(training),
        "validation": len(validation),
        "test": len(testing)
    }

    print(label, summary[label])

totals = Counter()

for counts in summary.values():
    totals.update(counts)

output = {
    "dataset": "Fruits-360 100x100",
    "source_commit": subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"],
        text=True
    ).strip(),
    "seed": 42,
    "classes": sorted(CLASSES),
    "source_folders": CLASSES,
    "class_counts": summary,
    "totals": dict(totals)
}

with (ROOT / "results/cnn_dataset_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(output, f, indent=2)

print("\nDATASET TOTALS:")
print(json.dumps(dict(totals), indent=2))
print("CNN dataset preparation completed.")

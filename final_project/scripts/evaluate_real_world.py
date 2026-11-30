import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recognize import IngredientRecognizer

recognizer = IngredientRecognizer(
    checkpoint=ROOT / "models/ingredient_cnn.pth"
)

directory = ROOT / "data/real_world"

if not directory.exists():
    raise SystemExit(
        "Create data/real_world and add labeled photos."
    )

results = []

for folder in sorted(directory.iterdir()):

    if not folder.is_dir():
        continue

    if folder.name not in recognizer.classes:
        print("Unsupported label:", folder.name)
        continue

    for image in sorted(folder.iterdir()):

        if image.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        try:
            prediction = recognizer.predict(image)
        except Exception as exc:
            print("Image error:", image.name, exc)
            continue

        record = {
            "file": image.name,
            "actual": folder.name,
            "predicted": prediction["prediction"],
            "confidence": prediction["confidence"],
            "correct": (
                folder.name == prediction["prediction"]
            ),
            "top3_correct": folder.name in [
                p["ingredient"]
                for p in prediction["alternatives"]
            ],
            "low_confidence": prediction["low_confidence"]
        }

        results.append(record)

        print(json.dumps(record))

if not results:
    raise SystemExit("No valid images found.")

summary = {
    "images": len(results),
    "top1_accuracy": sum(
        r["correct"] for r in results
    ) / len(results),
    "top3_accuracy": sum(
        r["top3_correct"] for r in results
    ) / len(results),
    "low_confidence_count": sum(
        r["low_confidence"] for r in results
    ),
    "predictions": results
}

with (ROOT / "results/cnn_real_world.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\nREAL-WORLD EVALUATION")
print(json.dumps(summary, indent=2))

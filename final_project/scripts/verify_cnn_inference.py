import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recognize import IngredientRecognizer

recognizer = IngredientRecognizer(
    checkpoint=ROOT / "models/ingredient_cnn.pth"
)

records = []

for folder in sorted((ROOT / "data/cnn/test").iterdir()):

    if not folder.is_dir():
        continue

    for image in sorted(folder.iterdir()):

        if image.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        prediction = recognizer.predict(image)

        records.append({
            "actual": folder.name,
            "predicted": prediction["prediction"],
            "correct": (
                folder.name == prediction["prediction"]
            )
        })

    print("Completed:", folder.name, flush=True)

if not records:
    raise RuntimeError("No test images found.")

accuracy = sum(
    r["correct"] for r in records
) / len(records)

original = json.loads(
    (ROOT / "results/cnn_evaluation.json").read_text(
        encoding="utf-8-sig"
    )
)

summary = {
    "test_images": len(records),
    "inference_accuracy": accuracy,
    "original_test_accuracy": original["test_accuracy"],
    "accuracy_consistent": abs(
        accuracy - original["test_accuracy"]
    ) < 0.000001
}

with (ROOT / "results/cnn_inference_verification.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))

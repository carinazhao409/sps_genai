import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recognize import IngredientRecognizer

recognizer = IngredientRecognizer(
    checkpoint=ROOT / "models/ingredient_cnn_v2.pth"
)

correct = 0
total = 0

for folder in sorted((ROOT / "data/cnn/test").iterdir()):

    if not folder.is_dir():
        continue

    for image in sorted(folder.iterdir()):

        if image.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        prediction = recognizer.predict(image)

        correct += int(
            prediction["prediction"] == folder.name
        )

        total += 1

    print("Completed:", folder.name, flush=True)

if total == 0:
    raise RuntimeError("No test images found.")

accuracy = correct / total

original = json.loads(
    (ROOT / "results/cnn_v2_evaluation.json").read_text(
        encoding="utf-8-sig"
    )
)

summary = {
    "model": "CNN V2",
    "test_images": total,
    "correct_predictions": correct,
    "inference_accuracy": accuracy,
    "original_test_accuracy": original["test_accuracy"],
    "accuracy_consistent": abs(
        accuracy - original["test_accuracy"]
    ) < 0.000001
}

path = ROOT / "results/cnn_v2_inference_verification.json"

path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))

if not summary["accuracy_consistent"]:
    raise RuntimeError("Inference accuracy mismatch.")

import sys
import json
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fridge_app.recognize import IngredientRecognizer

# Load CNN V1 using the original recognition module.
v1 = IngredientRecognizer()

# Load CNN V2 using the same inference implementation.
source = ROOT / "fridge_app/recognize.py"
code = source.read_text(encoding="utf-8-sig")

if "ingredient_cnn.pth" not in code:
    raise RuntimeError(
        "Checkpoint filename not found in recognize.py"
    )

code = code.replace(
    "ingredient_cnn.pth",
    "ingredient_cnn_v2.pth"
)

module = types.ModuleType("fridge_app.recognize_v2")
module.__file__ = str(source)
module.__package__ = "fridge_app"
sys.modules[module.__name__] = module

exec(compile(code, str(source), "exec"), module.__dict__)

v2 = module.IngredientRecognizer()

records = []
summaries = {}

for dataset in ["real_world", "real_world_holdout"]:

    directory = ROOT / "data" / dataset

    if not directory.exists():
        print("Dataset unavailable:", dataset)
        continue

    dataset_records = []

    for folder in sorted(directory.iterdir()):

        if not folder.is_dir():
            continue

        if folder.name not in v1.classes:
            continue

        for image in sorted(folder.iterdir()):

            if image.suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            for version, model in [
                ("CNN V1", v1),
                ("CNN V2", v2)
            ]:

                prediction = model.predict(image)

                top3 = [
                    p["ingredient"]
                    for p in prediction["alternatives"]
                ]

                record = {
                    "dataset": dataset,
                    "model": version,
                    "file": image.name,
                    "actual": folder.name,
                    "predicted": prediction["prediction"],
                    "confidence": prediction["confidence"],
                    "correct": (
                        folder.name == prediction["prediction"]
                    ),
                    "top3_correct": (
                        folder.name == prediction["prediction"]
                        or folder.name in top3
                    ),
                    "low_confidence": prediction["low_confidence"]
                }

                dataset_records.append(record)
                records.append(record)

                print(
                    dataset,
                    version,
                    folder.name,
                    "->",
                    prediction["prediction"],
                    flush=True
                )

    summaries[dataset] = {}

    for version in ["CNN V1", "CNN V2"]:

        rows = [
            r for r in dataset_records
            if r["model"] == version
        ]

        if not rows:
            continue

        n = len(rows)

        summaries[dataset][version] = {
            "images": n,
            "correct": sum(r["correct"] for r in rows),
            "top1_accuracy": sum(
                r["correct"] for r in rows
            ) / n,
            "top3_accuracy": sum(
                r["top3_correct"] for r in rows
            ) / n,
            "mean_confidence": sum(
                r["confidence"] for r in rows
            ) / n,
            "low_confidence_count": sum(
                r["low_confidence"] for r in rows
            )
        }

if not records:
    raise RuntimeError("No valid external images found.")

output = {
    "summary": summaries,
    "predictions": records
}

path = ROOT / "results/cnn_robustness_comparison.json"

path.write_text(
    json.dumps(output, indent=2),
    encoding="utf-8"
)

print("\nFINAL COMPARISON")
print(json.dumps(summaries, indent=2))
print("\nSaved:", path)

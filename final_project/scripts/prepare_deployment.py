import sys
import json
import shutil
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/recipes.csv"
RESULTS = ROOT / "results"

RAW.parent.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

if not RAW.exists():
    import kagglehub

    print("Downloading Food.com recipes...")

    source = kagglehub.dataset_download(
        "irkaal/foodcom-recipes-and-reviews/versions/2",
        path="recipes.csv"
    )

    shutil.copy2(source, RAW)

else:
    print("Using existing Food.com dataset.")

commands = [
    ["preprocess.py", "--limit", "30000"],
    ["clean_domain.py"],
    ["audit_recipe_quality.py"]
]

for command in commands:

    script = ROOT / "scripts" / command[0]

    print("\nRunning:", command[0], flush=True)

    subprocess.run(
        [sys.executable, str(script), *command[1:]],
        cwd=ROOT,
        check=True
    )

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()

manifest = {
    "source": "Food.com Recipes and Reviews",
    "dataset_version": 2,
    "raw_sha256": sha256(RAW),
    "splits": {}
}

for split in ["train", "validation", "test"]:

    path = ROOT / "data/deployment" / f"{split}.jsonl"

    with path.open(encoding="utf-8") as f:
        count = sum(1 for line in f if line.strip())

    manifest["splits"][split] = {
        "records": count,
        "bytes": path.stat().st_size,
        "sha256": sha256(path)
    }

with (RESULTS / "deployment_manifest.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(manifest, f, indent=2)

print(json.dumps(manifest, indent=2))
print("\nDeployment preparation completed.")

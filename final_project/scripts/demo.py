import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from fridge_app.recommend import load,recommend
recipes=load(ROOT/'data/processed/train.jsonl')
for r in recommend(recipes,['egg','tomato','onion','salt','olive oil'],30):
    print(f"{r['name']} | {r['coverage']:.1%} | {r['minutes']} min | missing: {', '.join(r['missing'])}")

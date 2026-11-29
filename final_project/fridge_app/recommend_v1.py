import json
from pathlib import Path
from .ingredients import normalize

def recommend(recipes, inventory, max_minutes=60, k=5):
    available={normalize(x) for x in inventory if x.strip()}; results=[]
    if not available: return []
    for r in recipes:
        if r['minutes']>max_minutes: continue
        required=set(r['ingredients']); matched=required & available; missing=required-available
        if not matched: continue
        coverage=len(matched)/len(required); score=coverage-0.05*len(missing)
        results.append({**r,'matched':sorted(matched),'missing':sorted(missing),'coverage':coverage,'score':score})
    return sorted(results,key=lambda r:(-r['score'],-r['coverage'],r['minutes'],r['id']))[:k]

def load(path):
    with Path(path).open(encoding='utf-8') as f: return [json.loads(line) for line in f]

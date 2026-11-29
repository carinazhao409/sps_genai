import argparse, json, random, hashlib, sys
from pathlib import Path
from collections import Counter
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fridge_app.ingredients import normalize, parse_list, minutes

def main():
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=30000); p.add_argument('--input',type=Path,default=ROOT/'data/raw/recipes.csv'); args=p.parse_args()
    if args.limit < 10: p.error('limit must be at least 10')
    rng=random.Random(42); sample=[]; seen=set(); counts=Counter()
    cols=['RecipeId','Name','RecipeIngredientParts','RecipeIngredientQuantities','RecipeInstructions','TotalTime','RecipeCategory','Keywords','AggregatedRating','ReviewCount','Calories','ProteinContent','RecipeServings']
    for chunk in pd.read_csv(args.input,usecols=cols,chunksize=5000):
        for row in chunk.to_dict('records'):
            counts['raw']+=1
            parts=parse_list(row['RecipeIngredientParts']); steps=parse_list(row['RecipeInstructions']); duration=minutes(row['TotalTime'])
            if not parts or not steps or duration is None or not isinstance(row['Name'],str) or not all(isinstance(x,str) and x.strip() for x in parts+steps):
                counts['invalid']+=1; continue
            ingredients=sorted(set(normalize(x) for x in parts)); key=(normalize(row['Name']),tuple(ingredients)); digest=hashlib.sha256(repr(key).encode()).digest()
            if digest in seen: counts['duplicate']+=1; continue
            seen.add(digest); counts['valid']+=1
            quantities=parse_list(row['RecipeIngredientQuantities'])
            record={'id':int(row['RecipeId']),'name':row['Name'],'ingredients':ingredients,'original_ingredients':parts,'quantities':quantities if len(quantities)==len(parts) else None,'steps':steps,'minutes':duration,'category':row['RecipeCategory'] if pd.notna(row['RecipeCategory']) else '', 'keywords':[x for x in parse_list(row['Keywords']) if isinstance(x,str)]}
            for field in ['AggregatedRating','ReviewCount','Calories','ProteinContent','RecipeServings']:
                record[field]=float(row[field]) if pd.notna(row[field]) else None
            if len(sample)<args.limit: sample.append(record)
            else:
                j=rng.randrange(counts['valid'])
                if j<args.limit: sample[j]=record
    rng.shuffle(sample); n=len(sample); out=ROOT/'data/processed'; out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('train',sample[:int(.8*n)]),('validation',sample[int(.8*n):int(.9*n)]),('test',sample[int(.9*n):])]:
        with (out/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        counts[name]=len(rows)
    report=dict(counts); report['sample']=n; report['unique_ingredients']=len({i for r in sample for i in r['ingredients']}); report['missing_ratings']=sum(r['AggregatedRating'] is None for r in sample)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()

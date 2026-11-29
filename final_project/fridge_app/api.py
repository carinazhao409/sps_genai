from pathlib import Path
from contextlib import asynccontextmanager
import json, io
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal
from PIL import Image, ImageOps
from .hybrid import HybridRecommender
from .recognize import IngredientRecognizer
from .recommend_v2 import recommend
from .quality import filter_reliable_recipes, recipe_quality_warning
from .ingredients import normalize
ROOT=Path(__file__).resolve().parents[1]

@asynccontextmanager
async def lifespan(app):
    with (ROOT/'data/deployment/train.jsonl').open(encoding='utf-8') as f:
        app.state.recipes=[json.loads(line) for line in f]
    app.state.hybrid=HybridRecommender(app.state.recipes)
    app.state.cnn=IngredientRecognizer()
    yield

app=FastAPI(title='FridgeAI', lifespan=lifespan)
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
class Inventory(BaseModel):
    inventory:list[str]=Field(min_length=1,max_length=100)
class Request(Inventory):
    max_minutes:int=Field(default=60,ge=1,le=1440)
    k:int=Field(default=5,ge=1,le=20)
    strict:bool=True
    mode:Literal['practical','explore']='practical'
    diet:Literal['any','vegetarian','vegan']='any'
    cuisine:str=Field(default='',max_length=80)

def clean(items):
    result=sorted({normalize(x) for x in items if x.strip()})
    if not result: raise HTTPException(422,'Enter at least one ingredient')
    return result

def eligible(r, req):
    tags={str(x).lower().strip() for x in (r.get('keywords') or [])}
    tags.add(str(r.get('category','')).lower().strip())
    if req.diet!='any' and not (req.diet in tags or (req.diet=='vegetarian' and 'vegan' in tags)): return False
    if req.cuisine.strip() and req.cuisine.lower().strip() not in tags: return False
    return True

@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
@app.get('/health')
def health(): return {'status':'ok','recipes':len(app.state.recipes),'cnn':True,'vae':True}
@app.get('/ingredients')
def ingredients(): return {'classes':app.state.cnn.classes}
@app.post('/recognize')
async def recognize(file:UploadFile=File(...)):
    data=await file.read(8*1024*1024+1)
    if len(data)>8*1024*1024: raise HTTPException(413,'Image exceeds 8 MB')
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height>20_000_000: raise ValueError('Image too large')
            image=ImageOps.exif_transpose(im).convert('RGB')
    except Exception: raise HTTPException(422,'Invalid or oversized image')
    return app.state.cnn.predict(image)
@app.post('/suggest')
def suggest(req:Inventory): return {'suggestions':app.state.hybrid.predict_ingredients(clean(req.inventory),k=10)}
@app.post('/recommend')
def recommendations(req:Request):
    inv=clean(req.inventory)
    pool=[r for r in filter_reliable_recipes(app.state.recipes,req.strict) if eligible(r,req)]
    if req.mode=='practical': rows=recommend(pool,inv,max_minutes=req.max_minutes,k=req.k)
    else:
        ids={r['id'] for r in pool}
        rows=[r for r in app.state.hybrid.recommend(inv,max_minutes=req.max_minutes,k=len(app.state.recipes),alpha=.25) if r['id'] in ids][:req.k]
    return {'recipes':[{**r,'quality_warning':recipe_quality_warning(r)} for r in rows],'eligible_catalog':len(pool),'notice':'Coverage uses recorded ingredients only. Diet and cuisine filters use source tags, not verified dietary or allergy safety.'}
@app.get('/recipe/{recipe_id}')
def recipe(recipe_id:int):
    for r in app.state.recipes:
        if int(r['id'])==recipe_id: return {**r,'quality_warning':recipe_quality_warning(r)}
    raise HTTPException(404,'Recipe not found')

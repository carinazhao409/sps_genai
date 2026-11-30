FROM python:3.13-slim-bookworm
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY fridge_app fridge_app
COPY static static
COPY models/recipe_vae.pth models/ingredient_cnn_v2.pth models/
COPY data/deployment/train.jsonl data/deployment/train.jsonl
EXPOSE 8000
CMD ["python","-m","uvicorn","fridge_app.api:app","--host","0.0.0.0","--port","8000"]


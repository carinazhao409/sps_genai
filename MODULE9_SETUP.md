# Module 9 — Fine-tuned GPT-2 API

This project retains the existing FastAPI endpoints and adds `POST /generate_with_llm`.

## 1. Train (run locally, ideally with NVIDIA GPU)

```powershell
uv sync
uv run python train_gpt2.py --max-examples 200 --epochs 1
```

For a longer run, increase `--max-examples` and `--epochs`. The training script uses Nectar, 90/10 train/test splitting, PyTorch DataLoaders, AdamW, and a pretrained GPT-2 causal LM. It saves weights to `app/gpt2_qa_model/`. Training requires internet and enough RAM; CPU training may be slow.

## 2. Build and run Docker

```powershell
docker build -t sps-genai-module9 .
docker run --rm -p 8000:80 sps-genai-module9
```

**Train before building Docker** so the checkpoint is copied into the image. `.dockerignore` must not exclude `app/gpt2_qa_model/`. The old `uv.lock` is intentionally not used by the Docker build; run `uv lock` to regenerate it for reproducibility.

## 3. Test

Open http://localhost:8000/docs and choose `POST /generate_with_llm` with:

```json
{"start_word": "What is machine learning?", "length": 60}
```

The response is `{"generated_text": "..."}`. If weights are absent, the endpoint returns HTTP 503 rather than pretending that an untrained model is fine-tuned.

## Notes

- GPT-2 is a small base language model; answer quality is not guaranteed.
- The Nectar data format is parsed using `prompt` and the first answer in `answers`. Check dataset terms and accessibility before training.
- No training or Docker execution was performed as part of packaging this project.

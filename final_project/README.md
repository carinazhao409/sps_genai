# FridgeAI | Cook with what you have

**APAN 5560 — Applied Generative AI · Final project**  
Jiayi Wang · Ruoxuan Zhao · Zhenyuan Wei

FridgeAI is a research prototype for inventory-aware meal planning. It combines a custom convolutional neural network (CNN), a denoising variational autoencoder (VAE), and a recipe ranking engine to help households discover meals using ingredients they already have. Reducing avoidable food waste is the motivation, not a measured outcome of this study.

![FridgeAI homepage](docs/homepage.png)

## Quick start (Docker)

Prerequisites: Git, Docker with Linux containers, Python 3.13 (the development environment used 3.13.15), internet access for the initial dataset and dependency downloads, and sufficient disk space. Git LFS may be needed for unrelated large files in the course repository. The commands below use Windows PowerShell. Run them in a new terminal.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --depth 1 --single-branch --branch final-project-fridge-ai https://github.com/carinazhao409/sps_genai.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location sps_genai/final_project
python -m venv .venv-fridge
.\.venv-fridge\Scripts\python.exe -m pip install kagglehub==1.0.3
.\.venv-fridge\Scripts\python.exe scripts/prepare_deployment.py
```

The preparation script downloads Food.com dataset version 2 if `data/raw/recipes.csv` is absent, samples 30,000 recipes, cleans the domain, audits ingredient–quantity consistency and writes deployment JSONL files. If Kaggle access fails, obtain `recipes.csv` from the version 2 dataset linked below and place it at that path, then rerun the script. No CNN or VAE retraining is required for deployment. The trained checkpoints are tracked in Git.

Check the prepared catalog before building:

```powershell
Test-Path data/deployment/train.jsonl
Get-Content results/deployment_manifest.json
Get-FileHash data/deployment/train.jsonl -Algorithm SHA256
```

Expected training catalog: **23,554 records**, SHA-256 `182bbdd44c29aac1dab5cb343001b17d8efe6785da05fd27ea97616e084e1fef`. Compare against the committed manifest; investigate differences before treating the data as reproduced.

```powershell
docker build -t fridge-ai:final .
docker run -d --name fridge-ai -p 127.0.0.1:8000:8000 fridge-ai:final
docker logs fridge-ai
Invoke-RestMethod http://127.0.0.1:8000/health
```

Wait for `Application startup complete` before querying. Open [the application](http://127.0.0.1:8000) or [interactive API documentation](http://127.0.0.1:8000/docs).

Expected health response:

```json
{"status":"ok","recipes":23554,"cnn":true,"vae":true}
```

If the container name already exists, use `docker start fridge-ai` for the existing container, or remove that container with `docker rm -f fridge-ai` before recreating it. If port 8000 is occupied, map another host port (e.g. `127.0.0.1:8001:8000`) and update the URLs. Stop with `docker stop fridge-ai`.

**Verification scope:** the original Windows environment successfully reconstructed the dataset with identical split hashes, built the Docker image, started the server and queried the endpoints. A fresh Git clone was obtained, but full fresh-clone data preparation and deployment were deferred. The setup above is a documented reproduction procedure, not a claim of independent-machine validation.

## Application workflow

1. Upload a photograph of one supported ingredient type or enter ingredients manually.
2. Review the CNN's three candidates and explicitly confirm or correct the ingredient. Predictions never enter the inventory automatically.
3. Set cooking time, optional diet/cuisine source tags and quality screening.
4. Retrieve ranked recipes with matched ingredients, missing items, coverage and inventory utilization. Expand source ingredients and instructions.
5. Optionally explore complementary ingredient ideas from the trained VAE.


![Recipe recommendation results](docs/recommendations.png)


## System architecture

```mermaid
flowchart TD
    A[Ingredient photo] --> B[Custom CNN V2]
    B --> C[Top three candidates]
    C --> D[User confirmation or correction]
    M[Manual ingredient entry] --> D
    D --> I[Normalized inventory]
    I --> V[Denoising VAE]
    V --> S[Complementary ingredient ideas]
    V -. optional latent similarity .-> R[Recipe ranking]
    I --> R
    P[Time and source-tag preferences] --> R
    F[Food.com cleaned catalog] --> Q[Quality screening]
    Q --> R
    R --> O[Recipe matches and source instructions]
```

The default practical ranking does not use latent similarity. Experimental exploration uses a VAE similarity weight of 0.25. The generative component proposes ingredients, not validated cooking instructions or invented quantities. FastAPI serves the browser interface and model endpoints inside a CPU Docker container.

## Data and models

- [Food.com Recipes and Reviews](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews), version 2: 522,517 original records; 516,777 valid deduplicated records; 30,000 sampled; 29,447 after domain cleaning. Final splits: 23,554 train, 2,947 validation, 2,946 test.
- [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits): 12 selected ingredient classes, 4,407 training images, 1,112 validation images and 1,674 controlled test images. Images are resized to 64 × 64 pixels.
- CNN V1 is the baseline; V2 uses stronger augmentation including synthetic background changes. V2 is deployed as a candidate assistant, not an autonomous classifier.
- The denoising VAE learns a latent representation of multi-hot ingredient vectors using a 1,024-ingredient vocabulary. It was trained for 20 epochs and supports ingredient completion and experimental latent retrieval.

The strict catalog contains 3,903 count-consistent training recipes. Of the remaining records, 18,312 have ingredient–quantity count mismatches and 1,339 lack quantity information. Count agreement does not establish completeness or correct measurement units.

## Experimental results

### Ingredient recognition

| Metric | CNN V1 | CNN V2 |
|---|---:|---:|
| Controlled test accuracy | 96.77% | 97.49% |
| Controlled macro F1 | 96.93% | 97.61% |
| External top-1 (36 images) | 13.89% | 13.89% |
| External top-3 (36 images) | 30.56% | 44.44% |

![CNN V2 confusion matrix](results/cnn_v2_confusion_matrix.png)

The external set consists of 12 diagnostic images and 24 additional images used in model comparison. It is small and is not an independent post-selection benchmark. V2 improves candidate recall in the combined sample, but neither model reliably recognizes unconstrained photographs. High-confidence errors motivate mandatory confirmation and manual entry.

### Recipe ranking and ingredient generation

Validation (200 samples) compared similarity weights 0, 0.1, 0.25, 0.5 and 1. The selected default was 0. Held-out recipe evaluation (300 samples):

| Metric | Practical (alpha=0) | Pure VAE similarity (alpha=1) |
|---|---:|---:|
| Precision@5 | 37.93% | 9.80% |
| Recorded ingredient coverage | 70.26% | 41.62% |
| Inventory utilization | 39.97% | 48.75% |
| Mean missing ingredients | 0.99 | 4.66 |
| Mean ranking latency | 45.41 ms | 70.17 ms |

![Ranking evaluation](results/evaluation_precision_at_5.png)

Precision@5 is the experiment's coverage-based relevance proxy, not measured user satisfaction. Coverage is the fraction of a recipe's recorded ingredient types available; utilization is the fraction of available inventory types used. Missing ingredients are recorded recipe types absent from inventory. Latency is from the local evaluation, not an API service-level guarantee. VAE ingredient completion achieved test precision@10 of 9.87% and recall@10 of 39.81%. The VAE is retained as an optional exploration tool rather than the default ranker.

## API examples

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Startup status and catalog count |
| GET | `/ingredients` | Supported CNN classes |
| POST | `/recognize` | Multipart image upload (`file`) |
| POST | `/recommend` | Ranked recipes from inventory and preferences |
| POST | `/suggest` | Ten complementary ingredient ideas |
| GET | `/recipe/{recipe_id}` | Source recipe details |
| GET | `/docs` | Swagger UI |

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/ingredients"
$body = @{inventory=@('egg','tomato','onion','salt','olive oil'); max_minutes=30; k=5; strict=$true; mode='practical'; diet='any'; cuisine=''} | ConvertTo-Json
$r = Invoke-RestMethod "$base/recommend" -Method Post -ContentType 'application/json' -Body $body
$r.recipes | Select-Object name,minutes,coverage,utilization,missing
$s = @{inventory=@('egg','tomato','onion')} | ConvertTo-Json
Invoke-RestMethod "$base/suggest" -Method Post -ContentType 'application/json' -Body $s | ConvertTo-Json -Depth 10
```

For image recognition, replace the path with an actual local JPEG or PNG:

```powershell
curl.exe -X POST -F 'file=@C:/path/to/tomato.jpg' http://127.0.0.1:8000/recognize
```

The response contains the prediction, model confidence, alternatives, low-confidence flag and `requires_confirmation: true`. The API rejects uploads above 8 MB and invalid or oversized images. Model scores are not calibrated probabilities.

For the five-ingredient example, the recorded top results are Jacks Tomato Soup (20 min, 100% recorded coverage) and Spanish Omelet (25 min, 75% coverage, missing potato). The VAE example returns ideas such as ground beef, salt and butter; these are optional suggestions, not dietary advice.

## Repository organization

```text
final_project/
  fridge_app/       API, CNN, VAE, ranking and quality logic
  scripts/          Data preparation, training, evaluation and verification
  models/           CNN V1, CNN V2 and VAE checkpoints
  static/           Browser interface
  tests/            Automated API and ranking tests
  results/          Recorded metrics, plots, manifests and deployment logs
  docs/             Application screenshots
  data/             Generated locally; not tracked
  Dockerfile
  .dockerignore
  requirements.txt
  requirements-dev.txt
```

## Development and testing

`requirements-dev.txt` records the original development package versions. For a separate development environment, install those dependencies (use the appropriate CPU PyTorch wheels for your platform) and prepare the recipe data as above. The Dockerfile installs CPU PyTorch separately; its runtime dependencies are not fully pinned.

From `final_project/` in the configured development environment:

```powershell
python -m pytest tests/test_api.py tests/test_recognition_contract.py tests/test_stage1.py -v
```

Recorded result: **4 passed, 2 deprecation warnings** in 25.15 seconds. See [test log](results/final_api_test_log.txt). The final Docker checkpoint hash matches the local V2 checkpoint exactly; see [verification](results/final_docker_checkpoint_verification.json). The final [health response](results/final_docker_health.json), [recipe response](results/final_docker_recommendation.json), [recognition response](results/final_docker_recognition.json) and [VAE response](results/final_docker_vae.json) are retained as evidence.

Historical training and evaluation scripts are included; CNN V1 and V2 evaluations explicitly select their respective checkpoints. Repeating image experiments requires preparing the Fruits-360 data and obtaining the external photographs separately; those photographs are not included. Saved evaluation outputs remain available in `results/`.

## Limitations and next steps

- Real-world recognition is weak despite high controlled accuracy; collect representative images and evaluate calibration and generalization on an independent set.
- Source recipe records may omit ingredients or measurement units. Strict screening is not a safety or completeness guarantee.
- Diet and cuisine filters use source tags, not verified dietary or allergy safety. Review original ingredients and instructions before cooking.
- VAE similarity underperformed practical ranking on coverage-based metrics. Future work could improve conditional generation and evaluate usefulness with actual users.
- No measured reduction in household waste or completed human-subject evaluation is claimed.
- Independent deployment and fully pinned runtime dependencies remain future reproducibility work.

## References

- Food.com Recipes and Reviews, Kaggle dataset linked above.
- Fruits-360, Kaggle dataset linked above.
- Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational Bayes*. https://arxiv.org/abs/1312.6114
- Vincent, P., et al. (2008). *Extracting and Composing Robust Features with Denoising Autoencoders*. https://doi.org/10.1145/1390156.1390294

Academic research prototype for APAN 5560. Dataset and external image rights remain with their respective owners.

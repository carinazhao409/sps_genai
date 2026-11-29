# Assignment 5 — Reinforcement learning post-training

The existing Module 9 Nectar-fine-tuned GPT-2 is the starting policy. The chosen format is `Answer:` followed by 5–35 words and final punctuation. The generated continuation itself must contain the prefix; the prompt's existing Answer: marker is not counted. This is a deliberately simple formatting objective, not a factual accuracy reward.

REINFORCE samples four completions per question, scores them, subtracts a leave-one-out baseline and minimizes negative advantage times summed response-token log probability. Only the final transformer block and final normalization are updated to reduce CPU memory. No formatting is appended at inference. Training and evaluation prompts are separate; evaluation uses identical seeds before and after, one greedy and two sampled completions per prompt. The evaluation is small and not a guarantee of generalization.

## Windows PowerShell (from existing project root)

Merge this ZIP into the existing folder; retain .git, .venv, data and existing checkpoints. Do not delete your previous model. Run:

```powershell
uv sync
uv run python -m pytest tests/test_assignment5.py -v
Test-Path app/gpt2_qa_model/config.json
```

If the checkpoint is missing, restore it or run `uv run python train_gpt2.py --max-examples 200 --epochs 1` (requires internet).

```powershell
uv run python train_assignment5.py --steps 1 --group-size 2 --max-new-tokens 32 --output assignment5_smoke_model --results assignment5_smoke_results
uv run python train_assignment5.py --steps 80 --group-size 4 --max-new-tokens 48 --threads 4
```

The smoke run is not final evidence. Compare before.json and after.json in assignment5_results and inspect actual answers. If improvement is weak, try more steps and retain the original results separately. Do not claim improvement if it is not observed. The model may learn formatting without factual accuracy. Check greedy and sampled results separately.

```powershell
uv run fastapi run app/main.py --port 8000
```

Open http://localhost:8000/docs and test POST /generate_with_rl with `{"start_word":"What is a spreadsheet?","length":48}`. The endpoint returns raw generated text, reward and compliance. The original endpoint remains unchanged. Docker is optional: build after training with `docker build -t sps-genai-assignment5 .` and run `docker run --rm -p 8000:80 sps-genai-assignment5` after stopping the local server.

Commit source and actual results, not large weights:

```powershell
git add train_assignment5.py app/rl_format.py app/gpt2_rl.py app/main.py tests/test_assignment5.py ASSIGNMENT5_README.md .gitignore assignment5_results
git diff --cached --stat
git commit -m "Complete Assignment 5 reinforcement learning post-training"
git push origin main
```

The two unit tests passed in the packaging environment; real GPT-2 training and API/Docker execution remain local tasks. The original ZIP omitted checkpoints and the environment here lacks transformers.

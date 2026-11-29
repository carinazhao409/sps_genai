"""Supervised format warm-up for Assignment 5."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "app/gpt2_qa_model"
OUTPUT = ROOT / "app/gpt2_warmup_model"

EXAMPLES = [
    (
        "What is a database?",
        "Answer: A database stores and organizes information "
        "so users can retrieve and manage data efficiently."
    ),
    (
        "What is gravity?",
        "Answer: Gravity is a force that attracts objects "
        "with mass toward one another."
    ),
    (
        "Explain a histogram.",
        "Answer: A histogram displays the distribution of "
        "numerical data using intervals and bars."
    ),
    (
        "What is a neural network?",
        "Answer: A neural network learns patterns through "
        "connected layers of computational units."
    ),
    (
        "Why do plants need sunlight?",
        "Answer: Plants use sunlight as an energy source "
        "to produce food through photosynthesis."
    ),
    (
        "What is a primary key?",
        "Answer: A primary key uniquely identifies each "
        "record in a database table."
    ),
    (
        "Explain probability.",
        "Answer: Probability measures how likely an event "
        "is to occur."
    ),
    (
        "What is inflation?",
        "Answer: Inflation is a general increase in prices "
        "that reduces purchasing power over time."
    ),
    (
        "What is a computer?",
        "Answer: A computer processes information and "
        "performs tasks according to instructions."
    ),
    (
        "What is machine learning?",
        "Answer: Machine learning allows computers to "
        "learn patterns from data and make predictions."
    ),
    (
        "What is a variable?",
        "Answer: A variable represents a value that "
        "can change during a calculation or experiment."
    ),
    (
        "What is an algorithm?",
        "Answer: An algorithm is a sequence of steps "
        "designed to solve a particular problem."
    ),
    (
        "Explain data visualization.",
        "Answer: Data visualization uses charts and "
        "graphs to communicate patterns and insights."
    ),
    (
        "What is a sample?",
        "Answer: A sample is a subset of a population "
        "selected for observation or analysis."
    ),
    (
        "What is renewable energy?",
        "Answer: Renewable energy comes from naturally "
        "replenished sources such as sunlight and wind."
    ),
    (
        "What is a hypothesis?",
        "Answer: A hypothesis is a testable statement "
        "about an expected relationship or outcome."
    ),
]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(SOURCE)
    model = AutoModelForCausalLM.from_pretrained(SOURCE)
    model.to(device)

    # Keep most model parameters frozen.
    model.requires_grad_(False)
    model.transformer.h[-1].requires_grad_(True)
    model.transformer.ln_f.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.0002
    )

    model.train()

    epochs = 5

    for epoch in range(epochs):
        total_loss = 0.0

        order = torch.randperm(len(EXAMPLES)).tolist()

        for index in order:
            question, answer = EXAMPLES[index]

            prompt = f"Question: {question}\n"

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False,
                return_tensors="pt"
            ).input_ids.to(device)

            answer_ids = tokenizer(
                answer,
                add_special_tokens=False,
                return_tensors="pt"
            ).input_ids.to(device)

            eos = torch.tensor(
                [[tokenizer.eos_token_id]],
                device=device
            )

            input_ids = torch.cat(
                [prompt_ids, answer_ids, eos],
                dim=1
            )

            labels = input_ids.clone()

            # Only calculate loss on the answer tokens.
            labels[:, :prompt_ids.shape[1]] = -100

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                labels=labels,
                use_cache=False
            )

            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters()
                 if p.requires_grad],
                1.0
            )

            optimizer.step()
            total_loss += loss.item()

        mean_loss = total_loss / len(EXAMPLES)

        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"mean loss = {mean_loss:.4f}",
            flush=True
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(OUTPUT)
    tokenizer.save_pretrained(OUTPUT)

    print(f"Saved warm-up model: {OUTPUT}")


if __name__ == "__main__":
    main()
"""REINFORCE post-training of the existing Module 9 GPT-2 checkpoint."""
import argparse
import csv
import json
import random
from pathlib import Path
import torch
from app.rl_format import format_reward

ROOT = Path(__file__).resolve().parent
TRAIN = ['What is a database?', 'What is gravity?', 'Explain a histogram.',
         'What is a neural network?', 'Why do plants need sunlight?',
         'What is a primary key?', 'Explain probability.', 'What is inflation?']
EVAL = ['What is a spreadsheet?', 'What is photosynthesis?', 'Explain a median.',
        'What is cloud computing?', 'Why is water important?', 'What is regression?']


def rollout(model, tokenizer, question, device, max_tokens, sample=True):
    prompt = tokenizer(f'Question: {question}\n', return_tensors='pt').input_ids.to(device)
    with torch.no_grad():
        ids = model.generate(prompt, attention_mask=torch.ones_like(prompt),
                             max_new_tokens=max_tokens, do_sample=sample,
                             pad_token_id=tokenizer.eos_token_id,
                             **({'temperature': 1.0, 'top_k': 0, 'top_p': 1.0} if sample else {}))
    text = tokenizer.decode(ids[0, prompt.shape[1]:], skip_special_tokens=True).strip()
    return prompt, ids, text


def sequence_logprob(model, prompt, ids):
    # Only sampled response tokens are actions; prompt tokens are excluded.
    start = prompt.shape[1]
    logits = model(ids, use_cache=False).logits[:, start-1:-1, :]
    return logits.log_softmax(-1).gather(-1, ids[:, start:].unsqueeze(-1)).sum()


def evaluate(model, tokenizer, device, max_tokens, seed):
    torch.manual_seed(seed)
    rows = []
    for q in EVAL:
        for sample in (False, True, True):
            _, _, text = rollout(model, tokenizer, q, device, max_tokens, sample)
            reward, compliant = format_reward(text)
            rows.append(dict(question=q, mode='sample' if sample else 'greedy',
                             response=text, reward=reward, compliant=compliant))
    return dict(mean_reward=sum(r['reward'] for r in rows)/len(rows),
                compliance=sum(r['compliant'] for r in rows)/len(rows), examples=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=80)
    p.add_argument('--group-size', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=48)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output', type=Path, default=ROOT/'app/gpt2_rl_model')
    p.add_argument('--results', type=Path, default=ROOT/'assignment5_results')
    p.add_argument(
    '--source',
    type=Path,
    default=ROOT/'app/gpt2_qa_model'
)
    a = p.parse_args()
    if a.steps < 1 or a.group_size < 2 or a.max_new_tokens < 1:
        p.error('Positive steps/tokens and group size >= 2 required')
    source = a.source
    if not (source/'config.json').exists():
        p.error('Module 9 checkpoint missing. Run train_gpt2.py first.')
    if a.output.resolve() == source.resolve():
        p.error('Do not overwrite the Module 9 checkpoint.')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source).to(device)
    # Freeze most weights to reduce CPU memory; update the final transformer block.
    model.requires_grad_(False)
    model.transformer.h[-1].requires_grad_(True)
    model.transformer.ln_f.requires_grad_(True)
    model.eval()  # Disable dropout, but gradients remain enabled.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    a.results.mkdir(parents=True, exist_ok=True)
    print('Device:', device, 'Trainable parameters:', sum(p.numel() for p in params), flush=True)
    before = evaluate(model, tokenizer, device, a.max_new_tokens, 123)
    (a.results/'before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
    print('Before:', before['mean_reward'], before['compliance'], flush=True)
    torch.manual_seed(42)
    with (a.results/'training.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['step','mean_reward','compliance','loss'])
        for step in range(1, a.steps+1):
            q = rng.choice(TRAIN)
            samples = [rollout(model, tokenizer, q, device, a.max_new_tokens) for _ in range(a.group_size)]
            scores = [format_reward(s[2]) for s in samples]
            rewards = torch.tensor([s[0] for s in scores], device=device)
            # Leave-one-out baseline is independent of each sampled action.
            advantages = rewards - (rewards.sum()-rewards)/(a.group_size-1)
            optimizer.zero_grad()
            total_loss = 0.0
            for (prompt, ids, _), advantage in zip(samples, advantages):
                loss = -advantage * sequence_logprob(model, prompt, ids) / a.group_size
                loss.backward(); total_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            mean = rewards.mean().item(); rate = sum(s[1] for s in scores)/len(scores)
            writer.writerow([step, mean, rate, total_loss]); f.flush()
            print(f'Step {step}/{a.steps}: reward={mean:.3f}, compliance={rate:.0%}, loss={total_loss:.3f}', flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.output); tokenizer.save_pretrained(a.output)
    after = evaluate(model, tokenizer, device, a.max_new_tokens, 123)
    (a.results/'after.json').write_text(json.dumps(after, indent=2), encoding='utf-8')
    print('After:', after['mean_reward'], after['compliance'], flush=True)
    print('Saved:', a.output, flush=True)


if __name__ == '__main__':
    main()

"""Fine-tune openai-community/gpt2 on Nectar question-answer pairs.

Usage: uv run python train_gpt2.py --max-examples 200 --epochs 1
Requires internet for first dataset/model download; GPU strongly recommended.
"""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = 'openai-community/gpt2'
OUTPUT = Path(__file__).resolve().parent / 'app' / 'gpt2_qa_model'


def qa_pairs(records):
    """Extract user prompt and first assistant answer from Nectar's conversation format."""
    for record in records:
        prompt = record.get('prompt')
        answers = record.get('answers') or []
        if isinstance(prompt, str) and answers:
            answer = answers[0]
            if isinstance(answer, dict):
                answer = answer.get('answer') or answer.get('text') or answer.get('response')
            if isinstance(answer, str) and prompt.strip() and answer.strip():
                yield prompt.strip(), answer.strip()


class QADataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length=192):
        self.samples = []
        for question, answer in pairs:
            prefix = f'Question: {question}\nAnswer:'
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            answer_ids = tokenizer.encode(' ' + answer, add_special_tokens=False) + [tokenizer.eos_token_id]
            ids = (prefix_ids + answer_ids)[:max_length]
            labels = ([-100] * len(prefix_ids) + answer_ids)[:max_length]
            if any(x != -100 for x in labels):
                self.samples.append((ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def make_collator(tokenizer):
    def collate(batch):
        max_len = max(len(ids) for ids, _ in batch)
        ids = [x + [tokenizer.pad_token_id] * (max_len - len(x)) for x, _ in batch]
        labels = [y + [-100] * (max_len - len(y)) for _, y in batch]
        masks = [[1] * len(x) + [0] * (max_len - len(x)) for x, _ in batch]
        return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks),
                'labels': torch.tensor(labels)}
    return collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-examples', type=int, default=200)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    args = parser.parse_args()
    if args.max_examples < 10:
        parser.error('--max-examples must be at least 10')
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    raw = load_dataset('berkeley-nest/Nectar', split='train', streaming=True)
    pairs = list(qa_pairs(raw.take(args.max_examples * 5)))[:args.max_examples]
    if len(pairs) < 10:
        raise RuntimeError('Not enough QA pairs. Check Nectar dataset structure/access.')
    cutoff = max(1, int(len(pairs) * 0.9))
    train_data = QADataset(pairs[:cutoff], tokenizer)
    test_data = QADataset(pairs[cutoff:], tokenizer)
    if not train_data or not test_data:
        raise RuntimeError('Tokenization left an empty training or test set.')
    collate = make_collator(tokenizer)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, collate_fn=collate)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.eval()
        eval_loss = 0.0
        with torch.inference_mode():
            for batch in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                eval_loss += model(**batch).loss.item()
        print(f'Epoch {epoch+1}: train loss={total/len(train_loader):.4f}, '
              f'test loss={eval_loss/len(test_loader):.4f}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT, safe_serialization=True)
    tokenizer.save_pretrained(OUTPUT)
    print('Saved fine-tuned model to:', OUTPUT)


if __name__ == '__main__':
    main()

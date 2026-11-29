"""Load a locally fine-tuned GPT-2 model for question-answer generation."""
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent / 'gpt2_qa_model'
_model = None
_tokenizer = None


def generate_answer(question: str, max_new_tokens: int = 80) -> str:
    global _model, _tokenizer
    if not MODEL_DIR.joinpath('config.json').exists():
        raise FileNotFoundError('Fine-tuned GPT-2 weights not found. Run train_gpt2.py first.')
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        _model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR)).to('cpu')
        _model.eval()
    prompt = f'Question: {question.strip()}\nAnswer:'
    inputs = _tokenizer(prompt, return_tensors='pt', truncation=True, max_length=900)
    with torch.inference_mode():
        output = _model.generate(**inputs, max_new_tokens=max_new_tokens,
            pad_token_id=_tokenizer.eos_token_id, do_sample=False)
    answer = _tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return answer.split('\nQuestion:')[0].strip()

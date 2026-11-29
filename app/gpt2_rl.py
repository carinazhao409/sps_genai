from pathlib import Path
from app.rl_format import format_reward

MODEL_DIR = Path(__file__).resolve().parent / 'gpt2_rl_model_v4'
_model = _tokenizer = None


def generate_rl_answer(question, max_new_tokens=48):
    global _model, _tokenizer
    if not (MODEL_DIR/'config.json').exists():
        raise FileNotFoundError('Run train_assignment5.py first.')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).eval()
    inputs = _tokenizer(
    f'Question: {question.strip()}\n',
    return_tensors='pt',
    truncation=True,
    max_length=768
)
    with torch.inference_mode():
        ids = _model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=_tokenizer.eos_token_id)
    text = _tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    reward, compliant = format_reward(text)
    return {'generated_text': text, 'reward': reward, 'format_compliant': compliant}

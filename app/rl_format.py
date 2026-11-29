"""Reward function for reinforcement learning format training."""
import re

def format_reward(text):
    text = text.strip()

    prefix = text.startswith("Answer:")
    partial_prefix = text.startswith("Answer")

    body = text[len("Answer:"):].strip() if prefix else text
    words = re.findall(r"\b\w+\b", body)

    word_count = len(words)
    length_ok = 5 <= word_count <= 35
    ending_ok = body.endswith((".", "?", "!"))

    diversity = len(set(w.lower() for w in words)) / max(1, word_count)

    reward = 0.0

    # Reward the required prefix.
    if prefix:
        reward += 5.0
    elif partial_prefix:
        reward += 2.0
    else:
        reward -= 2.0

    # Reward an appropriate response length.
    if length_ok:
        reward += 1.0
    elif word_count > 35:
        reward -= min((word_count - 35) * 0.1, 2.0)
    else:
        reward -= 1.0

    # Reward complete sentences.
    if ending_ok:
        reward += 1.0

    # Discourage repetitive responses.
    reward += diversity

    # Additional reward for satisfying every requirement.
    compliant = prefix and length_ok and ending_ok

    if compliant:
        reward += 3.0

    return reward, bool(compliant)
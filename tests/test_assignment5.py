import torch
from app.rl_format import format_reward
from train_assignment5 import sequence_logprob


def test_reward():
    good = 'Answer: A database stores and organizes information.'
    bad = 'A database stores and organizes information.'
    assert format_reward(good)[1]
    assert not format_reward(bad)[1]
    assert format_reward(good)[0] > format_reward(bad)[0]
    assert not format_reward('Answer:')[1]


def test_policy_gradient():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.logits = torch.nn.Parameter(torch.zeros(1, 4, 3))
        def forward(self, ids, **kwargs):
            from types import SimpleNamespace
            return SimpleNamespace(logits=self.logits)
    model = Toy(); ids = torch.tensor([[0, 1, 2, 2]])
    loss = -sequence_logprob(model, ids[:, :2], ids)
    loss.backward()
    assert model.logits.grad[0, 0].abs().sum() == 0
    assert model.logits.grad[0, 1, 2] < 0
    assert model.logits.grad[0, 2, 2] < 0

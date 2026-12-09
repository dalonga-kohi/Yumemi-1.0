import math

import torch

from yumemi.model import GPT, GPTConfig


def test_lab_size_matches_spec():
    model = GPT(GPTConfig(vocab_size=95, block_size=256, n_layer=4, n_head=4, n_embd=128))
    assert abs(model.num_params() - 830_000) < 10_000


def test_untrained_loss_is_near_uniform():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32))
    idx, targets = torch.randint(0, 50, (2, 4, 16))
    logits, loss = model(idx, targets)
    assert logits.shape == (4, 16, 50)
    assert abs(loss.item() - math.log(50)) < 0.3


def test_prediction_ignores_future_tokens():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=20, block_size=8, n_layer=2, n_head=2, n_embd=16)).eval()
    idx = torch.randint(0, 20, (1, 8))
    changed = idx.clone()
    changed[0, 5:] = (changed[0, 5:] + 1) % 20
    with torch.no_grad():
        before, _ = model(idx)
        after, _ = model(changed)
    assert torch.allclose(before[0, :5], after[0, :5], atol=1e-6)
    assert not torch.allclose(before[0, 5], after[0, 5])


def test_generate_extends_prompt_within_vocab():
    model = GPT(GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=2, n_embd=16))
    prompt = torch.zeros((1, 3), dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=12, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 15)
    assert torch.equal(out[:, :3], prompt)
    assert int(out.max()) < 20

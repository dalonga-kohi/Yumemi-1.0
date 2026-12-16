import numpy as np
import pytest
import torch

from yumemi.data.pipeline import DatasetLayout
from yumemi.data.shards import ShardWriter, TokenDataset
from yumemi.train import TrainConfig, train


def _write(layout: DatasetLayout, corpus: str, split: str, docs: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    writer = ShardWriter(layout.tokens(corpus, split), vocab_size=12, eos_id=0, shard_tokens=500)
    for _ in range(docs):
        start = int(rng.integers(1, 12))
        writer.add([(start + i) % 11 + 1 for i in range(int(rng.integers(20, 60)))])
    writer.close()


@pytest.fixture
def dataset(tmp_path) -> DatasetLayout:
    layout = DatasetLayout(tmp_path / "dataset")
    _write(layout, "general", "train", docs=80, seed=0)
    _write(layout, "general", "val", docs=10, seed=1)
    return layout


def _config(layout: DatasetLayout, **changes) -> TrainConfig:
    base = {
        "name": "unit", "dataset": str(layout.root), "seed": 3, "steps": 30, "batch_size": 8,
        "model": {"block_size": 16, "n_layer": 1, "n_head": 2, "n_embd": 16},
        "lr": 1e-2, "warmup_steps": 5, "eval_every": 10, "checkpoint_every": 10, "device": "cpu",
        "evals": [{"corpus": "general", "split": "val"}],
    }
    return TrainConfig.model_validate(base | changes)


def test_training_lowers_held_out_bits(dataset, tmp_path):
    result = train(_config(dataset), tmp_path / "ckpt")
    history = result.history["general/val"]
    assert result.step == 30
    assert history[-1] < history[0] - 1.0
    assert (tmp_path / "ckpt" / "last.pt").exists()


def test_resume_after_interruption_matches_uninterrupted_run(dataset, tmp_path, monkeypatch):
    cfg = _config(dataset)
    straight = train(cfg, tmp_path / "straight")

    original = TokenDataset.random_windows
    calls = {"n": 0}

    def crash_on_step_15(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 15:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TokenDataset, "random_windows", crash_on_step_15)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, tmp_path / "resumed")
    monkeypatch.setattr(TokenDataset, "random_windows", original)

    resumed = train(cfg, tmp_path / "resumed")
    assert resumed.resumed_from == 10
    assert resumed.step == straight.step
    for name, tensor in straight.model.state_dict().items():
        assert torch.equal(tensor, resumed.model.state_dict()[name]), name


def test_resume_on_default_device(dataset, tmp_path):
    train(_config(dataset, steps=10, device="auto"), tmp_path / "ckpt")
    resumed = train(_config(dataset, steps=20, device="auto"), tmp_path / "ckpt")
    assert resumed.resumed_from == 10
    assert resumed.step == 20


def test_fresh_ignores_existing_checkpoint(dataset, tmp_path):
    train(_config(dataset, steps=10), tmp_path / "ckpt")
    again = train(_config(dataset, steps=10), tmp_path / "ckpt", fresh=True)
    assert again.resumed_from is None


def test_eval_split_shorter_than_context_is_rejected(tmp_path):
    layout = DatasetLayout(tmp_path / "dataset")
    _write(layout, "general", "train", docs=40, seed=0)
    writer = ShardWriter(layout.tokens("general", "val"), vocab_size=12, eos_id=0)
    writer.add([1, 2, 3])
    writer.close()
    with pytest.raises(ValueError, match="general/val"):
        train(_config(layout), tmp_path / "ckpt")

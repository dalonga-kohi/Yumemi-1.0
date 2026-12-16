from pathlib import Path
from typing import Any

from pydantic import Field

from yumemi.config.data import Strict, TraceConfig
from yumemi.paths import datasets_dir


class SplitRef(Strict):
    corpus: str
    split: str

    def __str__(self) -> str:
        return f"{self.corpus}/{self.split}"


class TrainConfig(Strict):
    name: str
    dataset: str
    seed: int = 1337
    device: str = "auto"
    train: SplitRef = Field(default_factory=lambda: SplitRef(corpus="general", split="train"))
    evals: list[SplitRef] = Field(default_factory=lambda: [SplitRef(corpus="general", split="val")])
    model: dict[str, Any] = Field(default_factory=dict)
    steps: int = 2500
    batch_size: int = 32
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_max_tokens: int = 262_144
    checkpoint_every: int = 250
    sample_tokens: int = 300
    trace: TraceConfig = Field(default_factory=TraceConfig)

    def dataset_root(self) -> Path:
        path = Path(self.dataset)
        return path if path.exists() else datasets_dir() / self.dataset

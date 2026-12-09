import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from yumemi.data.pipeline import DatasetLayout
from yumemi.data.shards import TokenDataset
from yumemi.model import GPT, GPTConfig
from yumemi.tracing import tracer
from yumemi.train.config import TrainConfig

CHECKPOINT = "last.pt"


@dataclass
class TrainResult:
    model: GPT
    step: int
    resumed_from: int | None
    history: dict[str, list[float]] = field(default_factory=dict)
    sample: list[int] = field(default_factory=list)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def learning_rate(cfg: TrainConfig, step: int) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    floor = cfg.lr * cfg.min_lr_ratio
    return floor + (cfg.lr - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def bits_per_token(model: GPT, data: TokenDataset, batch_size: int, max_tokens: int, device: torch.device) -> float:
    seq_len = model.cfg.block_size
    windows = data.sequential_windows(seq_len)
    total_nats, total_tokens = 0.0, 0
    was_training = model.training
    model.eval()
    while total_tokens < max_tokens:
        batch = [w for _, w in zip(range(batch_size), windows, strict=False)]
        if not batch:
            break
        x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
        y = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
        _, loss = model(x, y)
        total_nats += loss.item() * y.numel()
        total_tokens += y.numel()
    model.train(was_training)
    return total_nats / total_tokens / math.log(2)


def load_checkpoint(path: Path, device: torch.device) -> tuple[GPT, TrainConfig, dict[str, Any]]:
    state = torch.load(path / CHECKPOINT if path.is_dir() else path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig.model_validate(state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), TrainConfig.model_validate(state["train_config"]), state


def _optimizer(model: GPT, cfg: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": rest, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.99), fused=device.type == "cuda")


def _save(path: Path, state: dict[str, Any]) -> None:
    partial = path.with_suffix(".tmp")
    torch.save(state, partial)
    os.replace(partial, path)


def train(cfg: TrainConfig, out_dir: Path, fresh: bool = False) -> TrainResult:
    trace = tracer()
    torch.set_num_threads(os.cpu_count() or 1)
    device = resolve_device(cfg.device)
    layout = DatasetLayout(cfg.dataset_root())
    train_data = TokenDataset(layout.tokens(cfg.train.corpus, cfg.train.split))
    evals = {str(ref): TokenDataset(layout.tokens(ref.corpus, ref.split)) for ref in cfg.evals}
    model_cfg = GPTConfig(vocab_size=train_data.manifest["vocab_size"], **cfg.model)
    for name, data in evals.items():
        if data.tokens <= model_cfg.block_size + 1:
            raise ValueError(f"{name}: {data.tokens} tokens, needs more than block_size={model_cfg.block_size} + 1")

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GPT(model_cfg).to(device)
    optimizer = _optimizer(model, cfg, device)
    result = TrainResult(model=model, step=0, resumed_from=None, history={name: [] for name in evals})

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / CHECKPOINT
    if checkpoint.exists() and not fresh:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        result.step = result.resumed_from = state["step"]
        result.history = state["history"]
        trace.event("train.resume", step=result.step, checkpoint=str(checkpoint))
    trace.event("train.start", params=model.num_params(), device=str(device), threads=torch.get_num_threads(),
                train_tokens=train_data.tokens, model=model_cfg.model_dump())

    model.train()
    started, tokens_seen = time.perf_counter(), 0
    while result.step < cfg.steps:
        lr = learning_rate(cfg, result.step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = train_data.random_windows(cfg.batch_size, model_cfg.block_size, rng)
        _, loss = model(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        result.step += 1
        tokens_seen += y.size

        done = result.step == cfg.steps
        if result.step % cfg.eval_every == 0 or done:
            bits = {name: bits_per_token(model, data, cfg.batch_size, cfg.eval_max_tokens, device)
                    for name, data in evals.items()}
            for name, value in bits.items():
                result.history[name].append(value)
            elapsed = time.perf_counter() - started
            trace.event("train.eval", step=result.step, lr=round(lr, 6), train_loss=round(loss.item(), 4),
                        tokens_per_s=round(tokens_seen / elapsed), **{k: round(v, 4) for k, v in bits.items()})
        if result.step % cfg.checkpoint_every == 0 or done:
            _save(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                               "step": result.step, "history": result.history,
                               "model_config": model_cfg.model_dump(), "train_config": cfg.model_dump(mode="json")})

    prompt = torch.full((1, 1), train_data.eos_id, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    model.eval()
    result.sample = model.generate(prompt, cfg.sample_tokens, generator=generator)[0, 1:].tolist()
    final = {name: values[-1] for name, values in result.history.items() if values}
    trace.write_json("metrics.json", {"step": result.step, "bits_per_token": final, "history": result.history})
    return result

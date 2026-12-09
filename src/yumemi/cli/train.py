from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from yumemi import tracing
from yumemi.cli.console import configure_logging, console
from yumemi.config import load
from yumemi.data.pipeline import DatasetLayout
from yumemi.data.tokenization import load_saved
from yumemi.paths import checkpoints_dir, runs_dir
from yumemi.tracing import Level


def train(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Train config YAML.")],
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override, e.g. --set steps=100.")] = None,
    out: Annotated[Path | None, typer.Option(help="Checkpoint dir. Default data/checkpoints/<name>.")] = None,
    fresh: Annotated[bool, typer.Option(help="Start over even when a checkpoint exists.")] = False,
    trace: Annotated[str | None, typer.Option(help="off, info, debug or trace. Overrides config.")] = None,
) -> None:
    """Pretrain a model on a tokenized dataset; resumes from the last checkpoint."""
    from yumemi.train import TrainConfig
    from yumemi.train import train as run_training

    cfg = load(TrainConfig, config, overrides or [])
    level = Level.parse(trace or cfg.trace.level)
    configure_logging(level)
    checkpoint_dir = out or checkpoints_dir() / cfg.name
    with tracing.run(f"train-{cfg.name}", runs_dir(), level, config=cfg.model_dump(mode="json"),
                     sample_capacity=cfg.trace.sample_capacity, resource_interval_s=cfg.trace.resource_interval_s,
                     seed=cfg.seed) as active:
        result = run_training(cfg, checkpoint_dir, fresh=fresh)

    table = Table("split", "bits/token")
    for name, values in result.history.items():
        table.add_row(name, f"{values[-1]:.4f}" if values else "-")
    console.print(table)
    tokenizer = load_saved(DatasetLayout(cfg.dataset_root()).tokenizer)
    console.rule("sample")
    console.print(tokenizer.decode(result.sample), markup=False, emoji=False)
    console.print(f"checkpoint: {checkpoint_dir}\nrun: {active.dir}")


def sample(
    checkpoint: Annotated[Path, typer.Argument(exists=True, help="Checkpoint dir or .pt file.")],
    prompt: Annotated[str, typer.Option(help="Text to continue. Empty starts a new document.")] = "",
    tokens: Annotated[int, typer.Option(help="Tokens to generate.")] = 300,
    temperature: Annotated[float, typer.Option(help="Below 1 is safer, above 1 is wilder.")] = 0.8,
    seed: int = 0,
    device: str = "auto",
) -> None:
    """Show a checkpoint's size and scores, then generate text from it."""
    import torch

    from yumemi.train import load_checkpoint, resolve_device

    target = resolve_device(device)
    model, cfg, state = load_checkpoint(checkpoint, target)
    tokenizer = load_saved(DatasetLayout(cfg.dataset_root()).tokenizer)
    shape = model.cfg
    console.print(f"{cfg.name}: step {state['step']}, {model.num_params():,} params, {shape.n_layer} layers x "
                  f"{shape.n_embd} wide, {shape.n_head} heads, context {shape.block_size}, vocab {shape.vocab_size}")
    for name, values in state["history"].items():
        if values:
            console.print(f"  {name}: {values[-1]:.4f} bits/token")
    ids = tokenizer.encode(prompt) if prompt else [tokenizer.eos_id]
    start = torch.tensor([ids], dtype=torch.long, device=target)
    generator = torch.Generator(device=target).manual_seed(seed)
    out = model.generate(start, tokens, temperature=temperature, generator=generator)[0].tolist()
    console.rule("sample")
    console.print(tokenizer.decode(out), markup=False, emoji=False)

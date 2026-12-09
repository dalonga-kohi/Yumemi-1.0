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

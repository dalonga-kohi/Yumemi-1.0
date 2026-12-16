from pathlib import Path
from typing import Annotated

import numpy as np
import orjson
import typer
from rich.table import Table

from yumemi import tracing
from yumemi.cli.console import configure_logging, console
from yumemi.config import DataConfig, load
from yumemi.data.context import SourceContext
from yumemi.data.pipeline import STAGES, DatasetLayout, StageContext, run_stages
from yumemi.data.pipeline.components import catalog
from yumemi.data.shards import TokenDataset
from yumemi.data.tokenization import load_saved
from yumemi.paths import datasets_dir, runs_dir
from yumemi.tracing import Level

app = typer.Typer(help="Gather, clean, split and tokenize data.", no_args_is_help=True)


@app.command()
def build(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Data config YAML.")],
    stages: Annotated[str | None, typer.Option(help=f"Comma list of {','.join(STAGES)}.")] = None,
    overrides: Annotated[list[str] | None, typer.Option("--set", help="Override, e.g. --set seed=7.")] = None,
    trace: Annotated[str | None, typer.Option(help="off, info, debug or trace. Overrides config.")] = None,
    force: Annotated[bool, typer.Option(help="Rebuild stages even when outputs are fresh.")] = False,
    offline: Annotated[bool, typer.Option(help="Use only cached downloads.")] = False,
) -> None:
    cfg = load(DataConfig, config, overrides or [])
    level = Level.parse(trace or cfg.trace.level)
    configure_logging(level)
    layout = DatasetLayout(cfg.resolved_output_dir())
    source = SourceContext.default(seed=cfg.seed, offline=offline or cfg.offline)
    ctx = StageContext(cfg, layout, source, force)
    with tracing.run(f"data-{cfg.name}", runs_dir(), level, config=cfg.model_dump(mode="json"),
                     sample_capacity=cfg.trace.sample_capacity, resource_interval_s=cfg.trace.resource_interval_s,
                     seed=cfg.seed) as active:
        run_stages(ctx, stages.split(",") if stages else None)
    console.print(f"dataset: {layout.root}\nrun: {active.dir}")


@app.command()
def kinds() -> None:
    for registry, names in catalog().items():
        console.print(f"[bold]{registry}[/]: {', '.join(names) or '-'}")


@app.command()
def inspect(
    dataset: Annotated[str, typer.Argument(help="Dataset name under data/datasets or a path.")],
    samples: Annotated[int, typer.Option(help="Decoded documents to show per split.")] = 3,
    chars: Annotated[int, typer.Option(help="Max characters shown per document.")] = 300,
    seed: int = 0,
) -> None:
    root = Path(dataset) if Path(dataset).exists() else datasets_dir() / dataset
    layout = DatasetLayout(root)
    report = orjson.loads(layout.report.read_bytes())
    tokenizer = load_saved(layout.tokenizer)
    rng = np.random.default_rng(seed)
    table = Table("corpus", "split", "records", "tokens", "chars/token", "doc tokens p50/p99")
    for corpus, info in report["corpora"].items():
        for split, stats in info["tokens"].items():
            pct = stats.get("doc_tokens", {})
            table.add_row(corpus, split, str(stats.get("docs")), f"{stats.get('tokens', 0):,}",
                          str(stats.get("chars_per_token")), f"{pct.get('p50')}/{pct.get('p99')}")
    console.print(table)
    for corpus, info in report["corpora"].items():
        for split in info["tokens"]:
            shards = TokenDataset(layout.tokens(corpus, split))
            for index in rng.choice(len(shards), size=min(samples, len(shards)), replace=False):
                text = tokenizer.decode(shards.document(int(index)).tolist())
                console.rule(f"{corpus}/{split} #{index}")
                encoding = console.encoding
                sample = text[:chars].encode(encoding, errors="backslashreplace").decode(encoding)
                console.print(sample, markup=False, emoji=False)

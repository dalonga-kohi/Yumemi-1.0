from pathlib import Path
from typing import Annotated

import orjson
import typer
from rich.table import Table

from yumemi.cli.console import console
from yumemi.data.jsonl import read_jsonl
from yumemi.paths import runs_dir

app = typer.Typer(help="Inspect traced runs.", no_args_is_help=True)


def _run_dirs(pattern: str = "*") -> list[Path]:
    return sorted(path for path in runs_dir().glob(pattern) if (path / "run.json").is_file())


def _resolve(run: str) -> Path:
    path = Path(run)
    if run != "latest" and path.is_dir():
        return path
    matches = _run_dirs() if run == "latest" else _run_dirs(f"*{run}*")
    if not matches:
        raise typer.BadParameter(f"no run matching {run!r} in {runs_dir()}")
    return matches[-1]


@app.command("list")
def list_runs(limit: int = 20) -> None:
    table = Table("run", "duration s", "events")
    for path in _run_dirs()[::-1][:limit]:
        summary = path / "summary.json"
        duration = orjson.loads(summary.read_bytes())["duration_s"] if summary.exists() else "running/crashed"
        events = path / "events.jsonl"
        table.add_row(path.name, str(duration), str(sum(1 for _ in events.open("rb")) if events.exists() else 0))
    console.print(table)


@app.command()
def show(
    run: Annotated[str, typer.Argument(help="Run id, unique substring or path. 'latest' picks the newest.")] = "latest",
    top: int = 15,
) -> None:
    path = _resolve(run)
    summary = orjson.loads((path / "summary.json").read_bytes())
    console.print(f"[bold]{path.name}[/] {summary['duration_s']}s")
    spans = Table("span", "calls", "total s", "max s")
    for name, s in sorted(summary["spans"].items(), key=lambda kv: -kv[1]["total_s"])[:top]:
        spans.add_row(name, str(s["calls"]), str(s["total_s"]), str(s["max_s"]))
    console.print(spans)
    counters = Table("counter", "value")
    for name, value in summary["counters"].items():
        counters.add_row(name, f"{value:,}")
    console.print(counters)
    if summary["samples_seen"]:
        console.print("samples: " + ", ".join(f"{c} ({n})" for c, n in summary["samples_seen"].items()))


@app.command()
def events(
    run: Annotated[str, typer.Argument(help="Run id, substring or path.")] = "latest",
    kind: Annotated[str | None, typer.Option(help="Only events of this kind, e.g. span.end.")] = None,
    limit: int = 50,
) -> None:
    path = _resolve(run)
    shown = 0
    for event in read_jsonl(path / "events.jsonl"):
        if kind and event["kind"] != kind:
            continue
        console.print_json(data=event)
        shown += 1
        if shown >= limit:
            break

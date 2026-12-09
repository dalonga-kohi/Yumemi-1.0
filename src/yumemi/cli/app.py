import typer

from yumemi.cli import data, runs, train

app = typer.Typer(help="Yumemi: an always-on, continually learning chat model.", no_args_is_help=True)
app.add_typer(data.app, name="data")
app.add_typer(runs.app, name="runs")
app.command()(train.train)
app.command()(train.sample)


def main() -> None:
    app()

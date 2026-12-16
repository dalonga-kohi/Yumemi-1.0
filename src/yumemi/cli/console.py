import logging

from rich.console import Console
from rich.logging import RichHandler

from yumemi.tracing import Level

console = Console()


def configure_logging(level: Level) -> None:
    logging.addLevelName(5, "TRACE")
    handler = RichHandler(console=console, show_path=False, rich_tracebacks=True, markup=False)
    root = logging.getLogger("yumemi")
    root.handlers[:] = [handler]
    root.setLevel(level.to_logging() if level != Level.OFF else logging.WARNING)
    root.propagate = False

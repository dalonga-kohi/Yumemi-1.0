from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from yumemi.tracing.levels import Level
from yumemi.tracing.run import RunTracer, Tracer

_NULL = Tracer()
_current: ContextVar[Tracer] = ContextVar("yumemi_tracer", default=_NULL)


def tracer() -> Tracer:
    return _current.get()


@contextmanager
def run(name: str, root: Path, level: Level = Level.INFO, **options: Any) -> Iterator[RunTracer]:
    active = RunTracer(name, root, level, **options)
    token = _current.set(active)
    try:
        yield active
    finally:
        _current.reset(token)
        active.close()


__all__ = ["Level", "RunTracer", "Tracer", "run", "tracer"]

import time
from collections.abc import Iterable, Iterator

from yumemi.tracing import Level, tracer


def track[T](items: Iterable[T], name: str, every: int = 10_000, level: Level = Level.INFO) -> Iterator[T]:
    trace = tracer()
    start = time.perf_counter()
    count = 0
    for item in items:
        count += 1
        if count % every == 0:
            elapsed = time.perf_counter() - start
            trace.event("progress", level, name=name, count=count, per_s=round(count / max(elapsed, 1e-9), 1))
        yield item
    elapsed = time.perf_counter() - start
    trace.event("progress.done", level, name=name, count=count, seconds=round(elapsed, 2))

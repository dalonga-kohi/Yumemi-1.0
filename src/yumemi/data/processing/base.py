from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

from yumemi.data.records import Record
from yumemi.registry import Registry
from yumemi.tracing import Level, tracer


class Step(Protocol):
    name: str

    def __call__(self, record: Record) -> Record | None: ...


steps: Registry[Step] = Registry("steps")

_scope: ContextVar[str] = ContextVar("yumemi_step_scope", default="")


@contextmanager
def step_scope(name: str) -> Iterator[None]:
    token = _scope.set(name)
    try:
        yield
    finally:
        _scope.reset(token)


def scoped(name: str) -> str:
    scope = _scope.get()
    return f"{scope}.{name}" if scope else name


def apply_steps[R: Record](records: Iterable[R], pipeline: Sequence[Step]) -> Iterator[R]:
    trace = tracer()
    for record in records:
        trace.count(scoped("records.in"))
        current: Record | None = record
        for step in pipeline:
            result = step(current)
            if result is None:
                trace.count(scoped(f"step.{step.name}.dropped"))
                trace.sample(scoped(f"dropped.{step.name}"), {"id": current.id, "text": current.text[:500]},
                             Level.TRACE)
                current = None
                break
            if result.text != current.text:
                trace.count(scoped(f"step.{step.name}.modified"))
                trace.sample(scoped(f"modified.{step.name}"),
                             {"id": current.id, "before": current.text[:300], "after": result.text[:300]}, Level.TRACE)
            current = result
        if current is not None:
            trace.count(scoped("records.out"))
            yield current

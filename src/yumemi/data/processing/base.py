from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol

from yumemi.data.records import Record
from yumemi.registry import Registry
from yumemi.tracing import Level, tracer


class Step(Protocol):
    name: str

    def __call__(self, record: Record) -> Record | None: ...


steps: Registry[Step] = Registry("steps")


def apply_steps[R: Record](records: Iterable[R], pipeline: Sequence[Step]) -> Iterator[R]:
    trace = tracer()
    for record in records:
        trace.count("records.in")
        current: Record | None = record
        for step in pipeline:
            result = step(current)
            if result is None:
                trace.count(f"step.{step.name}.dropped")
                trace.sample(f"dropped.{step.name}", {"id": current.id, "text": current.text[:500]}, Level.TRACE)
                current = None
                break
            if result.text != current.text:
                trace.count(f"step.{step.name}.modified")
                trace.sample(f"modified.{step.name}",
                             {"id": current.id, "before": current.text[:300], "after": result.text[:300]}, Level.TRACE)
            current = result
        if current is not None:
            trace.count("records.out")
            yield current

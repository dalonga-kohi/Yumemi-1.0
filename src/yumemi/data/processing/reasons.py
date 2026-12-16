from typing import Any

from yumemi.data.processing.base import scoped
from yumemi.data.records import Record
from yumemi.tracing import Level, tracer


def reject(step: str, reason: str, record: Record, **details: Any) -> None:
    trace = tracer()
    trace.count(scoped(f"step.{step}.reason.{reason}"))
    trace.sample(scoped(f"reason.{step}"), {"id": record.id, "reason": reason, **details}, Level.TRACE)

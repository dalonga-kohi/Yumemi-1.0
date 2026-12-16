from pathlib import Path
from typing import Any

import orjson

from yumemi import tracing
from yumemi.data.records import ChatMessage
from yumemi.tracing import Level

FIXTURES = Path(__file__).parent / "fixtures"


def load(factory: Any, **params: Any) -> list[ChatMessage]:
    params.setdefault("timezone", "UTC")
    return list(factory(**params).messages(None))


def traced(tmp_path: Path, factory: Any, **params: Any) -> tuple[list[ChatMessage], dict[str, Any], Path]:
    with tracing.run("ingest", tmp_path, Level.TRACE, resource_interval_s=None) as active:
        messages = load(factory, **params)
    summary = orjson.loads((active.dir / "summary.json").read_bytes())
    return messages, summary["counters"], active.dir

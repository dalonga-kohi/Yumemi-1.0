from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from yumemi.data.jsonl import JsonlWriter, atomic_jsonl_writer
from yumemi.data.pipeline import stamps
from yumemi.data.pipeline.codec import read_records
from yumemi.data.pipeline.context import StageContext
from yumemi.data.records import ChatMessage, Record
from yumemi.data.splits.base import splitters
from yumemi.tracing import tracer


@dataclass
class _SplitStats:
    records: int = 0
    chars: int = 0
    roles: dict[str, int] = field(default_factory=dict)
    sessions: set[str] = field(default_factory=set)
    first: datetime | None = None
    last: datetime | None = None

    def add(self, record: Record) -> None:
        self.records += 1
        self.chars += len(record.text)
        if isinstance(record, ChatMessage):
            self.roles[record.role.value] = self.roles.get(record.role.value, 0) + 1
            self.sessions.add(record.session_id)
            self.first = min(self.first or record.timestamp, record.timestamp)
            self.last = max(self.last or record.timestamp, record.timestamp)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"records": self.records, "chars": self.chars}
        if self.sessions:
            data |= {"roles": self.roles, "sessions": len(self.sessions), "first": self.first, "last": self.last}
        return data


def run(ctx: StageContext) -> None:
    trace = tracer()
    for corpus, cfg in ctx.config.corpora.items():
        source = ctx.layout.processed(corpus)
        index = ctx.layout.split_index(corpus)
        key = stamps.fingerprint(stamps.read(source), cfg.splitter.model_dump(), ctx.config.seed)
        if not ctx.force and stamps.is_fresh(index, key):
            trace.event("stage.skip", stage="split", corpus=corpus, reason="fresh")
            continue
        index.parent.mkdir(parents=True, exist_ok=True)
        for stale in index.parent.glob("*.jsonl.gz*"):
            stale.unlink()
        splitter = splitters.build(cfg.splitter)
        stats: dict[str, _SplitStats] = {}
        with trace.span(f"split.{corpus}", splitter=cfg.splitter.model_dump()) as info:
            splitter.fit(read_records(source, cfg.kind))
            with ExitStack() as stack:
                writers: dict[str, JsonlWriter] = {}
                for record in read_records(source, cfg.kind):
                    name = splitter.assign(record)
                    if name not in writers:
                        writers[name] = stack.enter_context(atomic_jsonl_writer(ctx.layout.split(corpus, name)))
                        stats[name] = _SplitStats()
                    writers[name].write(record.to_dict())
                    stats[name].add(record)
            summary = {name: s.to_dict() for name, s in sorted(stats.items())}
            info.update(splits=summary)
        for name, split_stats in summary.items():
            trace.count(f"split.{corpus}.{name}", split_stats["records"])
            stamps.mark(ctx.layout.split(corpus, name), key, split_stats)
        index.write_text(",".join(summary))
        stamps.mark(index, key, summary)

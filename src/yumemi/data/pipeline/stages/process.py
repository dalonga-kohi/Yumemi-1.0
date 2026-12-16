from collections.abc import Iterable, Iterator

from yumemi.data.jsonl import atomic_jsonl_writer
from yumemi.data.pipeline import stamps
from yumemi.data.pipeline.codec import read_many
from yumemi.data.pipeline.context import StageContext
from yumemi.data.processing.base import apply_steps, step_scope, steps
from yumemi.data.records import Record
from yumemi.tracing import tracer
from yumemi.tracing.progress import track


class _Tally:
    def __init__(self) -> None:
        self.records = 0
        self.chars = 0

    def through[R: Record](self, records: Iterable[R]) -> Iterator[R]:
        for record in records:
            self.records += 1
            self.chars += len(record.text)
            yield record


def run(ctx: StageContext) -> None:
    trace = tracer()
    for corpus, cfg in ctx.config.corpora.items():
        inputs = ctx.layout.raw_files(corpus)
        output = ctx.layout.processed(corpus)
        key = stamps.fingerprint([stamps.read(p) for p in inputs], [s.model_dump() for s in cfg.steps])
        if not ctx.force and stamps.is_fresh(output, key):
            trace.event("stage.skip", stage="process", corpus=corpus, reason="fresh")
            continue
        pipeline = [steps.build(spec) for spec in cfg.steps]
        before, after = _Tally(), _Tally()
        with trace.span(f"process.{corpus}", steps=[s.kind for s in cfg.steps]) as info:
            records = before.through(track(read_many(inputs, cfg.kind), f"process.{corpus}"))
            with atomic_jsonl_writer(output) as writer, step_scope(corpus):
                for record in after.through(apply_steps(records, pipeline)):
                    writer.write(record.to_dict())
            stats = {"records_in": before.records, "records_out": after.records, "chars_in": before.chars,
                     "chars_out": after.chars, "kept_fraction": round(after.records / max(before.records, 1), 4)}
            info.update(stats)
        stamps.mark(output, key, stats)

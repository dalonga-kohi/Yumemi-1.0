from collections.abc import Iterator

from yumemi.data.jsonl import atomic_jsonl_writer
from yumemi.data.pipeline import stamps
from yumemi.data.pipeline.context import StageContext
from yumemi.data.records import Record
from yumemi.data.sources.base import chat_sources, text_sources
from yumemi.registry import ComponentSpec
from yumemi.tracing import Level, tracer
from yumemi.tracing.progress import track


def _stream(kind: str, spec: ComponentSpec, ctx: StageContext) -> Iterator[Record]:
    if kind == "chat":
        return chat_sources.build(spec).messages(ctx.source)
    return text_sources.build(spec).documents(ctx.source)


def run(ctx: StageContext) -> None:
    trace = tracer()
    for corpus, cfg in ctx.config.corpora.items():
        for index, spec in enumerate(cfg.sources):
            output = ctx.layout.raw(corpus, index, spec.kind)
            key = stamps.fingerprint(cfg.kind, spec.model_dump(), ctx.config.seed)
            if not ctx.force and stamps.is_fresh(output, key):
                trace.event("stage.skip", stage="gather", corpus=corpus, source=spec.kind, reason="fresh")
                continue
            with trace.span(f"gather.{corpus}.{spec.kind}", source=spec.model_dump()) as info:
                chars = 0
                with atomic_jsonl_writer(output) as writer:
                    for record in track(_stream(cfg.kind, spec, ctx), f"gather.{corpus}.{spec.kind}"):
                        writer.write(record.to_dict())
                        chars += len(record.text)
                        trace.sample(f"raw.{corpus}", record.to_dict(), Level.TRACE)
                info.update(records=writer.count, chars=chars, path=str(output))
                trace.count(f"gather.{corpus}.records", writer.count)
                trace.count(f"gather.{corpus}.chars", chars)
            stamps.mark(output, key, {"records": writer.count, "chars": chars})

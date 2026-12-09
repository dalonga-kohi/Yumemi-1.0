from yumemi.data.jsonl import write_jsonl
from yumemi.data.pipeline import stamps
from yumemi.data.pipeline.context import StageContext
from yumemi.data.sources.base import probe_sources
from yumemi.tracing import Level, tracer


def run(ctx: StageContext) -> None:
    trace = tracer()
    for name, spec in ctx.config.probes.items():
        output = ctx.layout.probes(name)
        key = stamps.fingerprint(spec.model_dump(), ctx.config.seed)
        if not ctx.force and stamps.is_fresh(output, key):
            trace.event("stage.skip", stage="probes", probe=name, reason="fresh")
            continue
        with trace.span(f"probes.{name}", spec=spec.model_dump()) as info:
            rows = [p.to_dict() for p in probe_sources.build(spec).probes(ctx.source)]
            for row in rows:
                trace.sample(f"probes.{name}", row, Level.DEBUG)
            info.update(count=write_jsonl(output, rows))
        kinds = sorted({row["kind"] for row in rows})
        stamps.mark(output, key, {"count": len(rows), "kinds": kinds})

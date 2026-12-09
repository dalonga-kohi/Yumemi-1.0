from typing import Any

import orjson

from yumemi.data.pipeline import stamps
from yumemi.data.pipeline.context import StageContext
from yumemi.tracing import tracer


def build_report(ctx: StageContext) -> dict[str, Any]:
    layout = ctx.layout
    corpora: dict[str, Any] = {}
    for corpus, cfg in ctx.config.corpora.items():
        corpora[corpus] = {
            "kind": cfg.kind,
            "raw": {p.name: stamps.stats(p) for p in layout.raw_files(corpus)},
            "processed": stamps.stats(layout.processed(corpus)),
            "splits": stamps.stats(layout.split_index(corpus)),
            "tokens": {s: stamps.stats(layout.tokens(corpus, s) / "manifest.json") for s in layout.split_names(corpus)
                       if cfg.tokenize},
        }
    return {
        "name": ctx.config.name,
        "root": str(layout.root),
        "tokenizer": ctx.config.tokenizer.model_dump(),
        "corpora": corpora,
        "probes": {name: stamps.stats(layout.probes(name)) for name in ctx.config.probes},
    }


def run(ctx: StageContext) -> None:
    trace = tracer()
    report = build_report(ctx)
    output = ctx.layout.report
    payload = orjson.dumps(report, option=orjson.OPT_INDENT_2, default=str)
    if not ctx.force and output.exists() and output.read_bytes() == payload:
        trace.event("stage.skip", stage="report", reason="fresh")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(payload)
    trace.write_json("report.json", report)

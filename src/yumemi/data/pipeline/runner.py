from collections.abc import Callable, Sequence

from yumemi.data.pipeline import components
from yumemi.data.pipeline.context import StageContext
from yumemi.data.pipeline.stages import gather, probes, process, report, split, tokenize
from yumemi.tracing import tracer

STAGES: dict[str, Callable[[StageContext], None]] = {
    "gather": gather.run,
    "process": process.run,
    "split": split.run,
    "tokenize": tokenize.run,
    "probes": probes.run,
    "report": report.run,
}


def run_stages(ctx: StageContext, names: Sequence[str] | None = None) -> None:
    components.load()
    selected = list(names or STAGES)
    unknown = [n for n in selected if n not in STAGES]
    if unknown:
        raise KeyError(f"unknown stages {unknown}, known: {list(STAGES)}")
    trace = tracer()
    with trace.span("pipeline", dataset=ctx.config.name, stages=selected, root=str(ctx.layout.root)):
        for name in STAGES:
            if name in selected:
                with trace.span(name):
                    STAGES[name](ctx)

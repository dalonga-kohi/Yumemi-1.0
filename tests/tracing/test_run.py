import orjson
import pytest

from yumemi import tracing
from yumemi.data.jsonl import read_jsonl
from yumemi.tracing import Level


def test_run_writes_events_summary_and_samples(tmp_path):
    with tracing.run("unit", tmp_path, Level.TRACE, resource_interval_s=None) as active:
        trace = tracing.tracer()
        assert trace is active
        with trace.span("outer", items=3):
            trace.count("seen", 3)
            trace.sample("docs", {"text": "hi"}, Level.TRACE)
            trace.event("detail", Level.TRACE, value=1)

    events = list(read_jsonl(active.dir / "events.jsonl"))
    kinds = [e["kind"] for e in events]
    assert kinds == ["span.start", "detail", "span.end"]
    assert events[1]["span"] == "outer"
    summary = orjson.loads((active.dir / "summary.json").read_bytes())
    assert summary["counters"] == {"seen": 3}
    assert summary["spans"]["outer"]["calls"] == 1
    assert list(read_jsonl(active.dir / "samples" / "docs.jsonl")) == [{"text": "hi"}]
    assert (active.dir / "run.json").exists()
    assert tracing.tracer().level == Level.OFF


def test_level_filters_events(tmp_path):
    with tracing.run("quiet", tmp_path, Level.INFO, resource_interval_s=None) as active:
        tracing.tracer().event("noisy", Level.TRACE)
        tracing.tracer().event("loud", Level.INFO)
    assert [e["kind"] for e in read_jsonl(active.dir / "events.jsonl")] == ["loud"]


def test_span_records_error(tmp_path):
    with (
        tracing.run("err", tmp_path, Level.INFO, resource_interval_s=None) as active,
        pytest.raises(ValueError),
        tracing.tracer().span("boom"),
    ):
        raise ValueError("x")
    end = next(e for e in read_jsonl(active.dir / "events.jsonl") if e["kind"] == "span.end")
    assert "ValueError" in end["error"]

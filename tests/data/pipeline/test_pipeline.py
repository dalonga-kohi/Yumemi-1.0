from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import orjson
import pytest

from yumemi import tracing
from yumemi.config import DataConfig
from yumemi.data.context import SourceContext
from yumemi.data.jsonl import read_jsonl
from yumemi.data.pipeline import DatasetLayout, StageContext, run_stages
from yumemi.data.records import ChatMessage, Document, Probe, Role
from yumemi.data.shards import TokenDataset
from yumemi.data.sources.base import chat_sources, probe_sources, text_sources
from yumemi.data.tokenization import load_saved
from yumemi.tracing import Level


@dataclass
class FakeText:
    n: int
    name: str = "fake_text"

    def documents(self, ctx: SourceContext) -> Iterator[Document]:
        for i in range(self.n):
            yield Document(id=f"t{i}", text=f"to be or not to be, line {i}", source=self.name)
        yield Document(id="dup", text="to be or not to be, line 0", source=self.name)


@dataclass
class FakeChat:
    sessions: int
    name: str = "fake_chat"

    def messages(self, ctx: SourceContext) -> Iterator[ChatMessage]:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        for s in range(self.sessions):
            for m in range(4):
                role = Role.USER if m % 2 == 0 else Role.OTHER
                yield ChatMessage(id=f"s{s}m{m}", session_id=f"s{s}", timestamp=start + timedelta(days=s, minutes=m),
                                  author="me" if role is Role.USER else "friend", role=role,
                                  text=f"ngl session {s} msg {m} xd", source=self.name)


@dataclass
class FakeProbes:
    name: str = "fake_probes"

    def probes(self, ctx: SourceContext) -> Iterator[Probe]:
        yield Probe(id="p0", kind="fact_completion", prompt="my cat is named", answers=("pixel",))


@pytest.fixture(scope="module", autouse=True)
def fake_components():
    for registry, kind, factory in ((text_sources, "fake_text", FakeText), (chat_sources, "fake_chat", FakeChat),
                                    (probe_sources, "fake_probes", FakeProbes)):
        if kind not in registry.kinds():
            registry.register(kind)(factory)


def _config(tmp_path) -> DataConfig:
    return DataConfig.model_validate({
        "name": "unit",
        "output_dir": str(tmp_path / "dataset"),
        "tokenizer": {"spec": {"kind": "char"}},
        "corpora": {
            "general": {"kind": "text", "sources": [{"kind": "fake_text", "params": {"n": 50}}],
                        "steps": [{"kind": "normalize"}, {"kind": "exact_dedup"}]},
            "user": {"kind": "chat", "sources": [{"kind": "fake_chat", "params": {"sessions": 10}}],
                     "steps": [{"kind": "normalize"}],
                     "splitter": {"kind": "by_session_date", "params": {"test_sessions": 2, "val_sessions": 1}}},
        },
        "probes": {"facts": {"kind": "fake_probes"}},
    })


def _build(tmp_path, cfg: DataConfig) -> tuple[DatasetLayout, tracing.RunTracer]:
    layout = DatasetLayout(cfg.resolved_output_dir())
    ctx = StageContext(cfg, layout, SourceContext(cache_dir=tmp_path / "cache"))
    with tracing.run("pipeline", tmp_path / "runs", Level.TRACE, resource_interval_s=None) as active:
        run_stages(ctx)
    return layout, active


def test_pipeline_builds_tokenized_splits(tmp_path):
    layout, active = _build(tmp_path, _config(tmp_path))
    report = orjson.loads(layout.report.read_bytes())

    general = report["corpora"]["general"]
    assert general["processed"]["records_in"] == 51
    assert general["processed"]["records_out"] == 50
    assert sum(s["records"] for s in general["splits"].values()) == 50

    user = report["corpora"]["user"]
    assert user["splits"]["test"]["sessions"] == 2
    assert user["splits"]["val"]["sessions"] == 1
    assert user["splits"]["train"]["roles"] == {"user": 14, "other": 14}
    assert user["tokens"]["train"]["docs"] == 14

    tokenizer = load_saved(layout.tokenizer)
    first = TokenDataset(layout.tokens("user", "test")).document(0)
    assert tokenizer.decode(first.tolist()) == "ngl session 8 msg 0 xd"
    assert report["probes"]["facts"]["count"] == 1
    assert (active.dir / "samples").exists()


def test_rebuild_skips_fresh_stages(tmp_path):
    cfg = _config(tmp_path)
    _, first = _build(tmp_path, cfg)
    _, second = _build(tmp_path, cfg)
    assert first.dir != second.dir
    events = list(read_jsonl(second.dir / "events.jsonl"))
    assert {e["stage"] for e in events if e["kind"] == "stage.skip"} == {
        "gather", "process", "split", "tokenize", "probes", "report",
    }
    assert all(e.get("name") != "pipeline/tokenize/tokenizer.fit_char" for e in events)

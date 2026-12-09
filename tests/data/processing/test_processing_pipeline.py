from datetime import datetime

import orjson

from yumemi import tracing
from yumemi.data.jsonl import read_jsonl
from yumemi.data.processing import apply_steps, steps
from yumemi.data.records import ChatMessage, Document, Role
from yumemi.tracing import Level


def message(id: str, text: str, role: Role = Role.USER) -> ChatMessage:
    return ChatMessage(id=id, session_id="s", timestamp=datetime(2026, 1, 1), author="a", role=role, text=text,
                       source="test")


def test_all_kinds_registered():
    assert set(steps.kinds()) >= {"normalize", "length", "repetition", "quality", "exact_dedup", "near_dedup",
                                  "pii_scrub", "role_filter"}


def test_role_filter_keeps_user_and_documents_and_drops_other_roles():
    step = steps.build({"kind": "role_filter"})
    document = Document(id="d", text="x", source="test")
    other = message("o", "hi", Role.OTHER)
    assert step(document) is document
    assert step(message("u", "hi")) is not None
    assert step(other) is None
    assert steps.build({"kind": "role_filter", "params": {"roles": ["user", "other"]}})(other) is other


def test_apply_steps_counts_through_a_real_run(tmp_path):
    pipeline = [steps.build({"kind": kind, "params": params}) for kind, params in [
        ("normalize", {}),
        ("length", {"min_chars": 3}),
        ("pii_scrub", {}),
        ("exact_dedup", {}),
        ("role_filter", {}),
    ]]
    records = [
        message("1", "  NGL soooo 😭 xd  "),
        message("2", "ok"),
        message("3", "ngl SOOOO 😭 xd"),
        message("4", "mój numer +48 123 456 789"),
        message("5", "hello from the other side", Role.OTHER),
    ]
    with tracing.run("pipeline", tmp_path, Level.TRACE, resource_interval_s=None) as active:
        kept = list(apply_steps(records, pipeline))

    assert [(r.id, r.text) for r in kept] == [("1", "NGL soooo 😭 xd"), ("4", "mój numer <phone>")]
    counters = orjson.loads((active.dir / "summary.json").read_bytes())["counters"]
    assert counters["records.in"] == 5
    assert counters["records.out"] == 2
    assert counters["step.normalize.modified"] == 1
    assert counters["step.length.dropped"] == 1
    assert counters["step.length.reason.too_short"] == 1
    assert counters["step.pii_scrub.modified"] == 1
    assert counters["step.exact_dedup.dropped"] == 1
    assert counters["step.role_filter.reason.role"] == 1
    reasons = list(read_jsonl(active.dir / "samples" / "reason.length.jsonl"))
    assert reasons == [{"id": "2", "reason": "too_short", "chars": 2}]

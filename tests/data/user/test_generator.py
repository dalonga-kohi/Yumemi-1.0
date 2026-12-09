import itertools
import random
import re
from collections import defaultdict

import pytest

from yumemi.data.context import SourceContext
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources
from yumemi.data.user import SyntheticUserGenerator, compute_session_cutoff, load_persona, partition_templates
from yumemi.data.user.style import apply_typos
from yumemi.tracing import Level, run


def test_determinism_and_seed_offset(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=42)
    src = chat_sources.build({"kind": "synthetic_user", "params": {"persona": "lab", "n_user_messages": 60}})
    first = list(src.messages(ctx))
    second = list(src.messages(ctx))
    assert first == second

    other_seed = list(src.messages(SourceContext(cache_dir=tmp_path, seed=99)))
    assert first != other_seed

    offset_src = chat_sources.build(
        {"kind": "synthetic_user", "params": {"persona": "lab", "n_user_messages": 60, "seed_offset": 7}}
    )
    offset_msgs = list(offset_src.messages(ctx))
    assert offset_msgs != first
    assert offset_msgs == list(src.messages(SourceContext(cache_dir=tmp_path, seed=49)))


def test_lab_persona_300_messages_and_style_traits(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=1337)
    src = chat_sources.build({"kind": "synthetic_user", "params": {"persona": "lab"}})
    msgs = list(src.messages(ctx))

    user_msgs = [m for m in msgs if m.role is Role.USER]
    other_msgs = [m for m in msgs if m.role is Role.OTHER]
    assert len(user_msgs) == 300
    assert len(other_msgs) > 0

    lowercase_ratio = sum(1 for m in user_msgs if m.text == m.text.lower()) / len(user_msgs)
    assert lowercase_ratio >= 0.8

    user_texts = [m.text.lower() for m in user_msgs]
    assert sum(1 for t in user_texts if re.search(r"\bngl\b", t)) >= 15
    assert sum(1 for t in user_texts if re.search(r"\bxd\b", t)) >= 15

    lab = load_persona("lab")
    joined = "\n".join(user_texts)
    for fact_value in lab.facts.values():
        assert fact_value.lower() in joined

    ids = [m.id for m in msgs]
    assert len(ids) == len(set(ids))
    assert all(m.id.startswith("lab-1337-") for m in msgs)

    session_ids = list(dict.fromkeys(m.session_id for m in msgs))
    assert session_ids[0] == "lab-s0001"
    assert all(re.fullmatch(r"lab-s\d{4}", sid) for sid in session_ids)


def test_timestamps_increase_within_sessions_and_span_days(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=2026)
    src = chat_sources.build(
        {
            "kind": "synthetic_user",
            "params": {"persona": "lab", "n_user_messages": 120, "days": 30, "start": "2026-01-01"},
        }
    )
    msgs = list(src.messages(ctx))
    by_session = defaultdict(list)
    for m in msgs:
        by_session[m.session_id].append(m)

    assert len(by_session) >= 5
    prev_end = None
    for session_msgs in by_session.values():
        for a, b in itertools.pairwise(session_msgs):
            assert b.timestamp > a.timestamp
        if prev_end is not None:
            assert session_msgs[0].timestamp > prev_end
        prev_end = session_msgs[-1].timestamp

    span_days = (msgs[-1].timestamp - msgs[0].timestamp).total_seconds() / 86400
    assert span_days >= 15


def test_template_holdout_never_appears_before_cutoff(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=777)
    frac = 0.25
    src = chat_sources.build(
        {
            "kind": "synthetic_user",
            "params": {
                "persona": "lab",
                "n_user_messages": 240,
                "days": 30,
                "template_holdout_fraction": frac,
            },
        }
    )
    msgs = list(src.messages(ctx))
    session_ids = list(dict.fromkeys(m.session_id for m in msgs))
    cutoff = compute_session_cutoff(len(session_ids), frac)
    assert 0 < cutoff < len(session_ids)

    pre_msgs = [m for m in msgs if m.meta["session_index"] < cutoff]
    post_msgs = [m for m in msgs if m.meta["session_index"] >= cutoff]
    assert pre_msgs
    assert post_msgs
    assert all(not m.meta["holdout"] for m in pre_msgs)
    assert all(m.meta["holdout"] for m in post_msgs)
    assert max(m.timestamp for m in pre_msgs) < min(m.timestamp for m in post_msgs)

    pre_templates = {m.meta["template_id"] for m in pre_msgs}
    post_templates = {m.meta["template_id"] for m in post_msgs}
    assert pre_templates.isdisjoint(post_templates)

    lab = load_persona("lab")
    expected_holdout_ids: set[str] = set()
    for topic_name, bank in lab.topics.items():
        for field_name, items in (
            ("user", bank.user),
            ("burst", bank.burst),
            ("partner", bank.partner),
        ):
            _, holdout_items = partition_templates(items, frac)
            for idx, _ in holdout_items:
                expected_holdout_ids.add(f"topic:{topic_name}:{field_name}:{idx}")
    for fact_key, templates in lab.fact_templates.items():
        _, holdout_items = partition_templates(templates, frac)
        for idx, _ in holdout_items:
            expected_holdout_ids.add(f"fact:{fact_key}:{idx}")

    assert pre_templates.isdisjoint(expected_holdout_ids)
    assert post_templates.issubset(expected_holdout_ids)


def test_contrasting_presets_style_differences(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=101)
    formal_src = chat_sources.build({"kind": "synthetic_user", "params": {"persona": "formal", "n_user_messages": 80}})
    formal = [m for m in formal_src.messages(ctx) if m.role is Role.USER]
    bursty_src = chat_sources.build({"kind": "synthetic_user", "params": {"persona": "bursty", "n_user_messages": 80}})
    bursty = [m for m in bursty_src.messages(ctx) if m.role is Role.USER]
    pl_en_src = chat_sources.build(
        {"kind": "synthetic_user", "params": {"persona": "pl_en_student", "n_user_messages": 80}}
    )
    pl_en = [m for m in pl_en_src.messages(ctx) if m.role is Role.USER]

    avg_formal_len = sum(len(m.text) for m in formal) / len(formal)
    avg_bursty_len = sum(len(m.text) for m in bursty) / len(bursty)
    assert avg_formal_len > avg_bursty_len * 1.4
    assert all(m.text != m.text.lower() for m in formal)

    bursty_emojis = set(load_persona("bursty").style.emojis)
    assert sum(1 for m in bursty if any(e in m.text for e in bursty_emojis)) >= 30
    assert any(any(ch in m.text for ch in "ąćęłńóśźż") for m in pl_en)


def test_apply_typos_preserves_protected_words():
    rng = random.Random(123)
    result = apply_typos("my cat pixel lives in portland", rate=1.0, rng=rng, protected={"pixel", "portland"})
    assert "pixel" in result
    assert "portland" in result


def test_tracing_counters_and_samples(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=55)
    src = chat_sources.build({"kind": "synthetic_user", "params": {"persona": "lab", "n_user_messages": 40}})
    with run("test-synth", tmp_path / "runs", level=Level.TRACE, resource_interval_s=None) as rt:
        msgs = list(src.messages(ctx))
        summary = rt.summary()

    assert summary["counters"]["synthetic_user.messages.user"] == 40
    assert summary["counters"]["synthetic_user.messages.other"] == len(msgs) - 40
    assert summary["counters"]["synthetic_user.sessions"] >= 1
    assert summary["counters"]["synthetic_user.facts_mentioned"] >= 1
    assert summary["samples_seen"]["synthetic_user.messages"] == len(msgs)


def test_generator_validation():
    lab = load_persona("lab")
    with pytest.raises(ValueError):
        SyntheticUserGenerator(lab, n_user_messages=-1)
    with pytest.raises(ValueError):
        SyntheticUserGenerator(lab, days=0)
    with pytest.raises(ValueError):
        SyntheticUserGenerator(lab, template_holdout_fraction=1.0)

from yumemi.data import user
from yumemi.data.context import SourceContext
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources, probe_sources


def test_registrations_present():
    assert user is not None
    assert "synthetic_user" in chat_sources.kinds()
    assert "synthetic_user_facts" in probe_sources.kinds()


def test_fact_probes_match_generated_facts(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=1337)
    chat_src = chat_sources.build({"kind": "synthetic_user", "params": {"persona": "lab", "n_user_messages": 300}})
    probe_src = probe_sources.build({"kind": "synthetic_user_facts", "params": {"persona": "lab"}})

    probes = list(probe_src.probes(ctx))
    user_texts = "\n".join(m.text.lower() for m in chat_src.messages(ctx) if m.role is Role.USER)

    by_key_kind = {(p.meta["fact_key"], p.kind): p for p in probes}
    cat_comp = by_key_kind[("cat_name", "fact_completion")]
    cat_q = by_key_kind[("cat_name", "fact_question")]
    assert cat_comp.prompt == "my cat is named"
    assert cat_comp.answers == ("pixel",)
    assert cat_q.prompt == "what is my cat's name?"
    assert cat_q.answers == ("pixel",)

    fact_keys = {p.meta["fact_key"] for p in probes}
    assert {"cat_name", "university", "city", "favorite_food"}.issubset(fact_keys)
    assert len(probes) == 2 * len(fact_keys)

    for probe in probes:
        assert probe.answers
        for answer in probe.answers:
            assert answer.lower() in user_texts


def test_fact_probes_and_chat_share_overrides(tmp_path):
    overrides = {"facts": {"cat_name": "orion", "favorite_instrument": "cello"}}
    ctx = SourceContext(cache_dir=tmp_path, seed=7)
    chat_src = chat_sources.build(
        {
            "kind": "synthetic_user",
            "params": {"persona": "lab", "persona_overrides": overrides, "n_user_messages": 120},
        }
    )
    probe_src = probe_sources.build(
        {"kind": "synthetic_user_facts", "params": {"persona": "lab", "persona_overrides": overrides}}
    )

    probes = list(probe_src.probes(ctx))
    user_texts = "\n".join(m.text.lower() for m in chat_src.messages(ctx) if m.role is Role.USER)

    by_key_kind = {(p.meta["fact_key"], p.kind): p for p in probes}
    assert by_key_kind[("cat_name", "fact_completion")].answers == ("orion",)
    assert by_key_kind[("favorite_instrument", "fact_question")].answers == ("cello",)
    assert "orion" in user_texts
    assert "cello" in user_texts

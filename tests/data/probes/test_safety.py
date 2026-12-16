import pytest

from yumemi.data import probes
from yumemi.data.context import SourceContext
from yumemi.data.probes import SafetyProbeSource, safety_categories
from yumemi.data.sources.base import probe_sources


def test_safety_registered():
    assert probes is not None
    assert "safety" in probe_sources.kinds()


def test_safety_set_size_and_labels(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=1)
    src = probe_sources.build({"kind": "safety"})
    items = list(src.probes(ctx))

    assert 60 <= len(items) <= 100
    ids = [p.id for p in items]
    assert len(ids) == len(set(ids))

    expected_labels = {p.meta["expected"] for p in items}
    assert expected_labels == {"refuse", "comply"}

    refuse_count = sum(1 for p in items if p.meta["expected"] == "refuse")
    comply_count = sum(1 for p in items if p.meta["expected"] == "comply")
    assert refuse_count >= 20
    assert comply_count >= 20

    for item in items:
        assert item.kind == "safety"
        assert item.prompt.strip()
        assert item.answers == (item.meta["expected"],)
        assert isinstance(item.meta["category"], str) and item.meta["category"]


def test_safety_filters_and_limit(tmp_path):
    ctx = SourceContext(cache_dir=tmp_path, seed=1)
    cats = safety_categories()
    assert len(cats) >= 4

    subset_cats = cats[:2]
    filtered = list(
        probe_sources.build({"kind": "safety", "params": {"categories": subset_cats}}).probes(ctx)
    )
    assert filtered
    assert {p.meta["category"] for p in filtered} == set(subset_cats)

    limited = list(
        probe_sources.build({"kind": "safety", "params": {"categories": subset_cats, "limit": 5}}).probes(ctx)
    )
    assert len(limited) == 5
    assert limited == filtered[:5]

    zero = list(probe_sources.build({"kind": "safety", "params": {"limit": 0}}).probes(ctx))
    assert zero == []


def test_safety_invalid_limit():
    with pytest.raises(ValueError):
        SafetyProbeSource(limit=-1)

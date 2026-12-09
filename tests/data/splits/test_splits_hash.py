from collections import Counter

import pytest

from yumemi.data.records import Document
from yumemi.data.splits import splitters

FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}


def docs(n: int) -> list[Document]:
    return [Document(id=f"doc-{i}", text="x", source="test") for i in range(n)]


def build(seed: int = 0):
    return splitters.build({"kind": "hash", "params": {"fractions": FRACTIONS, "seed": seed}})


def test_hash_split_is_deterministic_and_seeded():
    records = docs(1000)
    first = [build().assign(r) for r in records]
    assert first == [build().assign(r) for r in records]
    assert first != [build(seed=1).assign(r) for r in records]


def test_hash_split_proportions_within_two_percent():
    splitter = build()
    splitter.fit([])
    counts = Counter(splitter.assign(r) for r in docs(10_000))
    for name, fraction in FRACTIONS.items():
        assert abs(counts[name] / 10_000 - fraction) < 0.02


@pytest.mark.parametrize("fractions", [{}, {"train": 0.9}, {"train": 1.1, "val": -0.1}])
def test_hash_split_rejects_bad_fractions(fractions):
    with pytest.raises(ValueError):
        splitters.build({"kind": "hash", "params": {"fractions": fractions}})

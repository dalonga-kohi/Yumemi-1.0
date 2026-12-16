from yumemi.data.processing.dedup import ExactDedup, NearDedup
from yumemi.data.records import Document


def doc(text: str, id: str = "d") -> Document:
    return Document(id=id, text=text, source="test")


def words(prefix: str, n: int = 200) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def test_exact_dedup_ignores_case_and_whitespace_only_for_hashing(counters):
    step = ExactDedup()
    first = doc("Hello  World")
    assert step(first) is first
    assert step(doc("hello world\n")) is None
    assert step(doc("hello there")) is not None
    assert counters()["step.exact_dedup.reason.duplicate"] == 1


def test_exact_dedup_instances_are_independent():
    assert ExactDedup()(doc("same")) is not None
    assert ExactDedup()(doc("same")) is not None


def test_near_dedup_drops_near_copies_and_keeps_distinct(trace, counters):
    step = NearDedup()
    base = words("w")
    variant = [*base[:100], "changed", *base[101:]]
    assert step(doc(" ".join(base))) is not None
    assert step(doc(" ".join(variant))) is None
    assert step(doc(" ".join(words("v")))) is not None
    assert counters()["step.near_dedup.reason.near_duplicate"] == 1
    assert trace.summary()["gauges"]["step.near_dedup.index_size"] == 2


def test_near_dedup_skips_short_texts():
    step = NearDedup(min_words=10)
    short = " ".join(words("w", 6))
    assert step(doc(short)) is not None
    assert step(doc(short)) is not None

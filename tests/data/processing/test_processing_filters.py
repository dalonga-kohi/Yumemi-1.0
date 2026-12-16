import pytest

from yumemi.data.processing.length import LengthFilter
from yumemi.data.processing.quality import QualityFilter
from yumemi.data.processing.repetition import RepetitionFilter
from yumemi.data.records import Document

WEB_TEXT = (
    "The river town grew slowly around the old mill. Farmers brought grain every autumn, and merchants followed "
    "with cloth, salt and news from distant cities. Over time the market square filled with stalls, a school "
    "opened near the chapel, and the first bridge replaced the ferry that had carried travelers for generations."
)


def doc(text: str) -> Document:
    return Document(id="d", text=text, source="test")


def test_length_keeps_text_within_bounds():
    record = doc("hello there friend")
    assert LengthFilter(min_chars=5, max_chars=100, min_words=3)(record) is record


@pytest.mark.parametrize(("step", "text", "reason"), [
    (LengthFilter(min_chars=5), "hey", "too_short"),
    (LengthFilter(max_chars=5), "hello there", "too_long"),
    (LengthFilter(min_words=3), "hello there", "too_few_words"),
])
def test_length_drops(counters, step, text, reason):
    assert step(doc(text)) is None
    assert counters()[f"step.length.reason.{reason}"] == 1


def test_repetition_keeps_web_text():
    record = doc(WEB_TEXT)
    assert RepetitionFilter()(record) is record


@pytest.mark.parametrize(("step", "text", "reason"), [
    (RepetitionFilter(), "\n".join(["buy now"] * 5 + ["unique line", "another line"]), "dup_lines"),
    (RepetitionFilter(max_dup_line_frac=1.0), "alpha beta\n\ngamma delta\n\nalpha beta\n\nalpha beta",
     "dup_paragraphs"),
    (RepetitionFilter(), "spam eggs spam eggs spam eggs and then some other words follow here", "top_2gram"),
])
def test_repetition_drops(counters, step, text, reason):
    assert step(doc(text)) is None
    assert counters()[f"step.repetition.reason.{reason}"] == 1


def test_quality_keeps_web_text():
    record = doc(WEB_TEXT)
    assert QualityFilter()(record) is record


LONG_LINE = "we walked along the quiet harbour and talked about the coming winter"


@pytest.mark.parametrize(("text", "reason"), [
    ("", "no_words"),
    ("123 456 789 000 111 abc", "low_alpha"),
    ("#tag #news #today these words are otherwise fine and normal", "symbols"),
    ("a b c d e f g", "word_length"),
    ("supercalifragilisticexpialidocious antidisestablishmentarianism", "word_length"),
    ("\n".join(f"• {LONG_LINE}" for _ in range(3)), "bullets"),
    (f"{LONG_LINE}...\n{LONG_LINE}...\n{LONG_LINE}", "ellipsis"),
])
def test_quality_drops(counters, text, reason):
    assert QualityFilter()(doc(text)) is None
    assert counters()[f"step.quality.reason.{reason}"] == 1

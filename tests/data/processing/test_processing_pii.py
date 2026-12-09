import pytest

from yumemi.data.processing.pii import PiiScrub
from yumemi.data.records import Document


def scrub(text: str, **toggles: bool) -> str:
    result = PiiScrub(**toggles)(Document(id="d", text=text, source="test"))
    assert result is not None
    return result.text


@pytest.mark.parametrize("phone", [
    "+48 123 456 789",
    "+48123456789",
    "+48-123-456-789",
    "0048 123 456 789",
    "(+48) 123 456 789",
    "123 456 789",
    "123-456-789",
    "123456789",
    "22 123 45 67",
    "+48 22 123 45 67",
    "+1 555 123 4567",
])
def test_scrubs_phone_numbers(phone):
    assert scrub(f"zadzwoń {phone}, dzięki") == "zadzwoń <phone>, dzięki"


@pytest.mark.parametrize(("text", "expected"), [
    ("pisz na jan.kowalski+test@example.com.pl!", "pisz na <email>!"),
    ("see https://example.com/a?b=1.", "see <url>."),
    ("(www.example.org/path)", "(<url>)"),
    ("karta 4111 1111 1111 1111 ok", "karta <number> ok"),
    ("konto PL61 1090 1014 0000 0712 1981 2874", "konto <number>"),
    ("konto 61109010140000071219812874", "konto <number>"),
])
def test_scrubs_other_pii(text, expected):
    assert scrub(text) == expected


def test_leaves_other_text_untouched():
    text = "NGL soooo 😭 xd, spotkanie 2024-12-05 o 12:30, mam 3 koty i 100 zł. Jan@ wrócił"
    assert scrub(text) == text


def test_patterns_are_toggleable():
    text = "mail a@b.com tel 123 456 789"
    assert scrub(text, emails=False) == "mail a@b.com tel <phone>"
    assert scrub(text, phones=False) == "mail <email> tel 123 456 789"


def test_counts_replacements(counters):
    scrub("a@b.com c@d.org 123 456 789")
    assert counters()["step.pii_scrub.emails"] == 2
    assert counters()["step.pii_scrub.phones"] == 1

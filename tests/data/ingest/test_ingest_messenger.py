from datetime import UTC, datetime

import pytest
from ingest_helpers import FIXTURES, load, traced

from yumemi.data.ingest.messenger import MessengerExport, repair_mojibake
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources


def test_registered():
    assert "messenger" in chat_sources.kinds()


def test_folder_with_several_files_is_merged_oldest_first_and_repaired(tmp_path):
    messages, counters, _ = traced(tmp_path, MessengerExport, path=FIXTURES / "messenger", user="Sebastian Test")
    assert [(m.author, m.role, m.text) for m in messages] == [
        ("Ania Łęcka", Role.OTHER, "Cześć"),
        ("Sebastian Test", Role.USER, "no hej"),
        ("Ania Łęcka", Role.OTHER, "Zażółć gęślą jaźń"),
        ("Sebastian Test", Role.USER, "świetnie, dzięki! 😀"),
    ]
    assert messages[0].timestamp == datetime(2026, 12, 9, 20, 23, tzinfo=UTC)
    assert messages[0].meta == {"chat": "Ania Łęcka"}
    assert len({m.session_id for m in messages}) == 1
    assert counters["ingest.messenger.parsed"] == 7
    assert counters["ingest.messenger.dropped_media"] == 1
    assert counters["ingest.messenger.dropped_system"] == 2
    assert counters["ingest.messenger.role.user"] == 2


def test_repaired_user_name_matches_polish_user_param():
    messages = load(MessengerExport, path=FIXTURES / "messenger", user="ania łęcka")
    assert [m.role for m in messages] == [Role.USER, Role.OTHER, Role.USER, Role.OTHER]


def facebook_encode(text: str) -> str:
    return text.encode("utf-8").decode("latin-1")


@pytest.mark.parametrize("fixed", ["Zażółć", "ąęłńśćźż ĄĘŁ", "😀", "ok ❤️", "Cześć 👋 co słychać?"])
def test_repairs_mojibake(fixed):
    broken = facebook_encode(fixed)
    assert broken != fixed
    assert repair_mojibake(broken) == fixed


@pytest.mark.parametrize("text", ["Zażółć gęślą jaźń", "😀", "no hej", "café", ""])
def test_leaves_correct_text_alone(text):
    assert repair_mojibake(text) == text

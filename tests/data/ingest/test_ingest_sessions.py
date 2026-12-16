from datetime import UTC, datetime, timedelta, timezone

import pytest

from yumemi.data.ingest.model import RawMessage
from yumemi.data.ingest.names import UserNames
from yumemi.data.ingest.sessions import chat_hash, message_id, session_id, sessionize

START = datetime(2026, 12, 9, 20, 0, tzinfo=UTC)
GAP = timedelta(minutes=120)
PLUS_TWO = timezone(timedelta(hours=2))


def raw(offset: timedelta) -> RawMessage:
    return RawMessage(START + offset, "a", "x")


def test_gap_equal_to_threshold_keeps_session_and_one_second_more_splits():
    messages = [raw(timedelta(0)), raw(GAP), raw(GAP + GAP + timedelta(seconds=1))]
    ids = [sid for sid, _ in sessionize("src", "chat", messages, GAP)]
    assert ids[0] == ids[1]
    assert ids[2] != ids[1]


def test_session_id_is_stable_and_names_chat_hash():
    assert session_id("src", "chat", START) == f"src-{chat_hash('chat')}-20261209T200000"
    assert session_id("src", "chat", START) == session_id("src", "chat", START.astimezone(PLUS_TWO))
    assert session_id("src", "other", START) != session_id("src", "chat", START)


def test_message_id_is_deterministic_and_sensitive_to_every_field():
    base = message_id("s", "c", START, "a", "t")
    assert base == message_id("s", "c", START.astimezone(PLUS_TWO), "a", "t")
    variants = [
        message_id("x", "c", START, "a", "t"),
        message_id("s", "x", START, "a", "t"),
        message_id("s", "c", START + timedelta(seconds=1), "a", "t"),
        message_id("s", "c", START, "x", "t"),
        message_id("s", "c", START, "a", "x"),
    ]
    assert len({base, *variants}) == 6


def test_names_match_case_insensitively_trimmed_and_with_lists():
    names = UserNames(["  Sebastian  K ", "seb"])
    assert names.matches("sebastian k")
    assert names.matches("SEB ")
    assert names.matches(None, "Sebastian\N{NO-BREAK SPACE}K")
    assert not names.matches("Ania", None)


def test_user_is_required():
    with pytest.raises(ValueError):
        UserNames([" "])

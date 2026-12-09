from datetime import UTC, datetime

from ingest_helpers import FIXTURES, load, traced

from yumemi.data.ingest.sessions import chat_hash
from yumemi.data.ingest.telegram import TelegramExport, flatten_text
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources


def test_registered():
    assert "telegram" in chat_sources.kinds()


def test_single_chat_with_entity_lists(tmp_path):
    messages, counters, _ = traced(tmp_path, TelegramExport, path=FIXTURES / "telegram_single", user="Sebastian")
    assert [(m.author, m.role, m.text) for m in messages] == [
        ("Sebastian", Role.USER, "hej, co tam?"),
        ("Ania", Role.OTHER, "zobacz https://example.org/zażółć xd"),
        ("Sebastian", Role.USER, "Żółć x = 1"),
    ]
    assert messages[0].timestamp == datetime(2026, 12, 9, 20, 23, 5, tzinfo=UTC)
    assert messages[0].meta == {"chat": "Ania"}
    assert counters["ingest.telegram.parsed"] == 5
    assert counters["ingest.telegram.dropped_media"] == 1
    assert counters["ingest.telegram.dropped_system"] == 1
    assert counters["ingest.telegram.bad_lines"] == 1
    assert counters["ingest.telegram.role.user"] == 2


def test_user_can_be_matched_by_telegram_id():
    messages = load(TelegramExport, path=FIXTURES / "telegram_single", user=["user1001"])
    assert [m.role for m in messages] == [Role.USER, Role.OTHER, Role.USER]


def test_full_export_keeps_same_named_chats_apart():
    messages = load(TelegramExport, path=FIXTURES / "telegram_full", user="Sebastian")
    assert [m.text for m in messages] == ["pierwszy", "drugi czat o tej samej nazwie"]
    assert messages[0].session_id != messages[1].session_id
    assert messages[0].session_id.startswith(f"telegram-{chat_hash('4242')}-")


def test_text_entities_flatten():
    assert flatten_text(["a ", {"type": "bold", "text": "b"}, " c"]) == "a b c"
    assert flatten_text("plain") == "plain"
    assert flatten_text(None) == ""


def test_unreadable_file_is_counted_not_fatal(tmp_path):
    path = tmp_path / "result.json"
    path.write_text("{not json", encoding="utf-8")
    messages, counters, _ = traced(tmp_path, TelegramExport, path=path, user="x")
    assert messages == []
    assert counters["ingest.telegram.bad_lines"] == 1

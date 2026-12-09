from datetime import UTC, datetime
from pathlib import Path

import pytest
from ingest_helpers import FIXTURES, load, traced

from yumemi.data.ingest.sessions import chat_hash
from yumemi.data.ingest.whatsapp import WhatsAppExport
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_registered():
    assert "whatsapp" in chat_sources.kinds()
    source = chat_sources.build({"kind": "whatsapp", "params": {"path": FIXTURES, "user": "Sebastian"}})
    assert isinstance(source, WhatsAppExport)


def test_polish_android_export(tmp_path):
    path = FIXTURES / "Czat WhatsApp z Ania.txt"
    messages, counters, _ = traced(tmp_path, WhatsAppExport, path=path, user="sebastian")
    assert [m.text for m in messages] == [
        "hej, co tam?",
        "Wszystko dobrze 😊",
        "ok xd\na druga linia\n\ntrzecia",
        "ĆŚŻ żółć",
        "równo dwie godziny po",
        "już nowa sesja",
    ]
    assert [m.role for m in messages] == [Role.USER, Role.OTHER, Role.USER, Role.USER, Role.OTHER, Role.USER]
    assert messages[0].timestamp == datetime(2026, 12, 9, 20, 23, tzinfo=UTC)
    assert messages[0].meta == {"chat": "Ania"}
    assert {m.source for m in messages} == {"whatsapp"}
    assert counters["ingest.whatsapp.parsed"] == 10
    assert counters["ingest.whatsapp.dropped_media"] == 1
    assert counters["ingest.whatsapp.dropped_system"] == 3
    assert counters["ingest.whatsapp.kept"] == 6
    assert counters["ingest.whatsapp.role.user"] == 4
    assert counters["ingest.whatsapp.role.other"] == 2
    assert counters["ingest.whatsapp.bad_lines"] == 1


def test_sessions_split_only_when_gap_exceeded(tmp_path):
    messages = load(WhatsAppExport, path=FIXTURES / "Czat WhatsApp z Ania.txt", user="Sebastian")
    sessions = [m.session_id for m in messages]
    assert len(set(sessions[:5])) == 1
    assert sessions[5] != sessions[4]
    assert all(s.startswith(f"whatsapp-{chat_hash('Ania')}-") for s in sessions)


def test_keep_media_and_system_when_requested():
    path = FIXTURES / "Czat WhatsApp z Ania.txt"
    messages = load(WhatsAppExport, path=path, user="Sebastian", drop_media=False, drop_system=False)
    texts = [m.text for m in messages]
    assert "<Pominięto multimedia>" in texts
    assert "Ta wiadomość została usunięta" in texts
    assert len(messages) == 10


def test_us_android_12h_with_caption_and_month_first():
    messages = load(WhatsAppExport, path=FIXTURES / "WhatsApp Chat with Sam.txt", user="Sam")
    assert [(m.author, m.text, m.role) for m in messages] == [
        ("Dana", "hey there", Role.OTHER),
        ("Dana", "past midnight", Role.OTHER),
        ("Sam", "look at this cat", Role.USER),
    ]
    assert [m.timestamp for m in messages] == [
        datetime(2026, 12, 9, 20, 23, tzinfo=UTC),
        datetime(2026, 12, 10, 0, 5, tzinfo=UTC),
        datetime(2026, 12, 10, 12, 30, tzinfo=UTC),
    ]
    assert len({m.session_id for m in messages}) == 3


def test_ios_polish_bracket_format_with_marks_and_seconds(tmp_path):
    path = write(
        tmp_path,
        "_chat.txt",
        "\N{LEFT-TO-RIGHT MARK}[09.12.2026, 20:23:05] Sebastian: hej\n"
        "[09.12.2026, 20:23:40] Ania: \N{LEFT-TO-RIGHT MARK}<załączono: 00000001-PHOTO-2026-12-09-20-23-40.jpg>\n"
        "\N{LEFT-TO-RIGHT MARK}[09.12.2026, 20:24:00] Ania: \N{LEFT-TO-RIGHT MARK}obraz pominięty\n"
        "[09.12.2026, 20:24:30] \N{LEFT-TO-RIGHT MARK}Ania utworzyła grupę „Test”\n"
        "[09.12.2026, 20:25:00] Ania: a: b\n",
    )
    messages = load(WhatsAppExport, path=path, user="Sebastian")
    assert [(m.author, m.text) for m in messages] == [("Sebastian", "hej"), ("Ania", "a: b")]
    assert messages[0].timestamp == datetime(2026, 12, 9, 20, 23, 5, tzinfo=UTC)
    assert messages[0].meta == {"chat": path.parent.name}


def test_ios_iso_dates_and_twelve_hour_clock(tmp_path):
    path = write(
        tmp_path,
        "x.txt",
        "[2026-12-09, 8:23:05 PM] Sebastian: hi\n[2026-12-09, 8:24:05\N{NARROW NO-BREAK SPACE}PM] Ania: yo\n",
    )
    messages = load(WhatsAppExport, path=path, user="Sebastian")
    assert [m.timestamp for m in messages] == [
        datetime(2026, 12, 9, 20, 23, 5, tzinfo=UTC),
        datetime(2026, 12, 9, 20, 24, 5, tzinfo=UTC),
    ]


def test_day_first_detected_from_large_day_number(tmp_path):
    path = write(tmp_path, "x.txt", "13/12/2026, 20:23 - A: x\n01/02/2026, 20:23 - B: y\n")
    messages = load(WhatsAppExport, path=path, user="A")
    assert [m.timestamp.month for m in messages] == [2, 12]


def test_edited_marker_and_deleted_variants(tmp_path):
    path = write(
        tmp_path,
        "x.txt",
        "9.12.2026, 20:23 - A: poprawione <This message was edited>\n"
        "9.12.2026, 20:24 - A: You deleted this message\n"
        "9.12.2026, 20:25 - A: Usunąłeś tę wiadomość\n",
    )
    assert [m.text for m in load(WhatsAppExport, path=path, user="A")] == ["poprawione"]


def test_message_mentioning_encryption_is_kept(tmp_path):
    path = write(tmp_path, "x.txt", "9.12.2026, 20:23 - A: Signal is end-to-end encrypted\n")
    assert [m.text for m in load(WhatsAppExport, path=path, user="A")] == ["Signal is end-to-end encrypted"]


def test_timestamps_follow_requested_timezone(tmp_path):
    path = write(tmp_path, "x.txt", "9.12.2026, 20:23 - A: x\n")
    [message] = load(WhatsAppExport, path=path, user="A", timezone="+02:00")
    assert message.timestamp.utcoffset().total_seconds() == 7200
    assert message.timestamp.astimezone(UTC).hour == 18


def test_local_timezone_by_default(tmp_path):
    path = write(tmp_path, "x.txt", "9.12.2026, 20:23 - A: x\n")
    [message] = list(WhatsAppExport(path=path, user="A").messages(None))
    assert message.timestamp.tzinfo is not None
    assert (message.timestamp.hour, message.timestamp.minute) == (20, 23)


def test_directory_is_globbed_and_missing_path_fails(tmp_path):
    write(tmp_path, "WhatsApp Chat with A.txt", "9.12.2026, 20:23 - Me: one\n")
    write(tmp_path, "WhatsApp Chat with B.txt", "9.12.2026, 20:24 - Me: two\n")
    messages = load(WhatsAppExport, path=tmp_path, user="Me")
    assert [(m.meta["chat"], m.text) for m in messages] == [("A", "one"), ("B", "two")]
    with pytest.raises(FileNotFoundError):
        load(WhatsAppExport, path=tmp_path / "missing", user="Me")


def test_messages_sorted_per_chat_even_if_file_is_not(tmp_path):
    path = write(tmp_path, "x.txt", "9.12.2026, 20:30 - A: late\n9.12.2026, 20:10 - A: early\n")
    assert [m.text for m in load(WhatsAppExport, path=path, user="A")] == ["early", "late"]

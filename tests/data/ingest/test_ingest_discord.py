from datetime import UTC, datetime

import pytest
from ingest_helpers import FIXTURES, load, traced

from yumemi.data.ingest.discord import DiscordExport
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources


def test_registered():
    assert "discord" in chat_sources.kinds()


def test_dm_export(tmp_path):
    messages, counters, _ = traced(tmp_path, DiscordExport, path=FIXTURES / "discord_dm.json", user="seb_test")
    assert [(m.author, m.role, m.text) for m in messages] == [
        ("Seb", Role.USER, "hej, co tam xd"),
        ("Ania", Role.OTHER, "ok"),
    ]
    assert messages[0].timestamp == datetime(2026, 12, 9, 20, 23, 5, 123000, tzinfo=UTC)
    assert messages[0].meta == {"chat": "Direct Messages / ania"}
    assert counters["ingest.discord.parsed"] == 4
    assert counters["ingest.discord.dropped_media"] == 1
    assert counters["ingest.discord.dropped_system"] == 1
    assert counters["ingest.discord.bad_lines"] == 1


@pytest.mark.parametrize("user", ["Seb", " SEB_TEST "])
def test_user_matches_nickname_or_username(user):
    messages = load(DiscordExport, path=FIXTURES / "discord_dm.json", user=user)
    assert [m.role for m in messages] == [Role.USER, Role.OTHER]

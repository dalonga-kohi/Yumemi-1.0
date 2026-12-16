from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson

from yumemi.data.ingest.base import ChatExport
from yumemi.data.ingest.model import Kind, RawChat, RawMessage
from yumemi.data.ingest.scan import FileScan
from yumemi.data.sources.base import chat_sources

MESSAGE_TYPES = {"Default", "Reply"}
ATTACHMENT_KEYS = ("attachments", "stickers", "embeds")


@chat_sources.register("discord")
class DiscordExport(ChatExport):
    name = "discord"
    patterns = ("*.json",)

    def read_file(self, path: Path, scan: FileScan) -> Iterator[RawChat]:
        try:
            data = orjson.loads(path.read_bytes())
            channel = data.get("channel") or {}
            entries = data["messages"]
            guild = (data.get("guild") or {}).get("name")
        except (orjson.JSONDecodeError, AttributeError, KeyError, TypeError) as error:
            scan.bad_line(1, f"unreadable export: {error!r}")
            return
        channel_name = str(channel.get("name") or path.stem)
        name = f"{guild} / {channel_name}" if guild else channel_name
        messages = []
        for number, entry in enumerate(entries, 1):
            try:
                messages.append(self._message(entry))
            except (KeyError, ValueError, TypeError, AttributeError):
                scan.bad_line(number, orjson.dumps(entry).decode())
        yield RawChat(str(channel.get("id", name)), name, messages)

    def _message(self, entry: dict[str, Any]) -> RawMessage:
        timestamp = self.zone.convert(datetime.fromisoformat(entry["timestamp"]))
        author = entry["author"]
        nickname, username = author.get("nickname"), author["name"]
        display = str(nickname or username)
        aliases = tuple(str(alias) for alias in (username, nickname) if alias)
        text = str(entry.get("content") or "")
        if entry.get("type") not in MESSAGE_TYPES or entry.get("callEndedTimestamp"):
            return RawMessage(timestamp, display, text, Kind.SYSTEM, aliases)
        if not text.strip():
            has_media = any(entry.get(key) for key in ATTACHMENT_KEYS)
            return RawMessage(timestamp, display, text, Kind.MEDIA if has_media else Kind.SYSTEM, aliases)
        return RawMessage(timestamp, display, text, Kind.TEXT, aliases)

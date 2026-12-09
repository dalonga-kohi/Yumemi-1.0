from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson

from yumemi.data.ingest.base import ChatExport
from yumemi.data.ingest.model import Kind, RawChat, RawMessage
from yumemi.data.ingest.scan import FileScan
from yumemi.data.sources.base import chat_sources

MEDIA_KEYS = ("photo", "file", "media_type", "location_information", "contact_information", "poll")


def flatten_text(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        return "".join(part if isinstance(part, str) else str(part.get("text", "")) for part in text)
    return ""


def iter_chats(data: dict[str, Any]) -> Iterator[dict[str, Any]]:
    if "chats" in data:
        yield from data["chats"].get("list", [])
        yield from data.get("left_chats", {}).get("list", [])
    elif "messages" in data:
        yield data


@chat_sources.register("telegram")
class TelegramExport(ChatExport):
    name = "telegram"
    patterns = ("result.json",)

    def read_file(self, path: Path, scan: FileScan) -> Iterator[RawChat]:
        try:
            data = orjson.loads(path.read_bytes())
            chats = list(iter_chats(data))
        except (orjson.JSONDecodeError, AttributeError, TypeError) as error:
            scan.bad_line(1, f"unreadable export: {error!r}")
            return
        for chat in chats:
            name = str(chat.get("name") or "Saved Messages")
            messages = []
            for number, entry in enumerate(chat.get("messages", []), 1):
                try:
                    messages.append(self._message(entry))
                except (KeyError, ValueError, TypeError, AttributeError, OverflowError, OSError):
                    scan.bad_line(number, orjson.dumps(entry).decode())
            yield RawChat(str(chat.get("id", name)), name, messages)

    def _message(self, entry: dict[str, Any]) -> RawMessage:
        if "date_unixtime" in entry:
            timestamp = self.zone.from_epoch(int(entry["date_unixtime"]))
        else:
            timestamp = self.zone.localize(datetime.fromisoformat(entry["date"]))
        text = flatten_text(entry.get("text", ""))
        if entry.get("type") == "service":
            author = str(entry.get("actor") or entry.get("from") or "system")
            return RawMessage(timestamp, author, text or str(entry.get("action", "")), Kind.SYSTEM)
        author = str(entry.get("from") or "Deleted Account")
        aliases = (str(entry["from_id"]),) if entry.get("from_id") else ()
        has_media = any(key in entry for key in MEDIA_KEYS)
        kind = Kind.MEDIA if has_media and not text.strip() else Kind.TEXT
        return RawMessage(timestamp, author, text, kind, aliases)

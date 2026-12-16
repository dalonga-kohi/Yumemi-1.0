import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import orjson

from yumemi.data.ingest.base import ChatExport
from yumemi.data.ingest.model import Kind, RawChat, RawMessage
from yumemi.data.ingest.scan import FileScan
from yumemi.data.sources.base import chat_sources

MEDIA_KEYS = ("photos", "videos", "audio_files", "gifs", "sticker", "files", "share")
SYSTEM_TYPES = {"Call", "Subscribe", "Unsubscribe"}
_FILE_NUMBER = re.compile(r"message_(\d+)\.json$")
_ATTACHMENT_NOTICE = re.compile(r".*(sent an attachment|wysłał(a|\(a\))? załącznik)\.?", re.IGNORECASE | re.DOTALL)


def repair_mojibake(text: str) -> str:
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _file_number(path: Path) -> int:
    match = _FILE_NUMBER.search(path.name)
    return int(match[1]) if match else 0


@chat_sources.register("messenger")
class MessengerExport(ChatExport):
    name = "messenger"
    patterns = ("message_*.json",)

    def groups(self, files: list[Path]) -> Iterator[list[Path]]:
        by_folder: dict[Path, list[Path]] = {}
        for file in files:
            by_folder.setdefault(file.parent, []).append(file)
        for folder in sorted(by_folder):
            yield sorted(by_folder[folder], key=_file_number, reverse=True)

    def read_file(self, path: Path, scan: FileScan) -> Iterator[RawChat]:
        try:
            data = orjson.loads(path.read_bytes())
            entries = data["messages"]
        except (orjson.JSONDecodeError, AttributeError, KeyError, TypeError) as error:
            scan.bad_line(1, f"unreadable export: {error!r}")
            return
        name = repair_mojibake(str(data.get("title") or path.parent.name))
        key = str(data.get("thread_path") or path.parent.name)
        messages = []
        for number, entry in reversed(list(enumerate(entries, 1))):
            try:
                messages.append(self._message(entry))
            except (KeyError, ValueError, TypeError, AttributeError, OverflowError, OSError):
                scan.bad_line(number, orjson.dumps(entry).decode())
        yield RawChat(key, name, messages)

    def _message(self, entry: dict[str, Any]) -> RawMessage:
        timestamp = self.zone.from_epoch(int(entry["timestamp_ms"]) / 1000)
        author = repair_mojibake(str(entry["sender_name"]))
        text = repair_mojibake(str(entry.get("content") or ""))
        if entry.get("is_unsent") or entry.get("type") in SYSTEM_TYPES:
            return RawMessage(timestamp, author, text, Kind.SYSTEM)
        if any(entry.get(key) for key in MEDIA_KEYS) and (not text.strip() or _ATTACHMENT_NOTICE.fullmatch(text)):
            return RawMessage(timestamp, author, text, Kind.MEDIA)
        return RawMessage(timestamp, author, text, Kind.TEXT if text.strip() else Kind.SYSTEM)

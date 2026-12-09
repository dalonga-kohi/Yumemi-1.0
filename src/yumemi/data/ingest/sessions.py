import hashlib
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta

from yumemi.data.ingest.model import RawMessage


def _digest(*parts: str, size: int) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:size]


def chat_hash(key: str) -> str:
    return _digest(key, size=8)


def message_id(source: str, chat_key: str, timestamp: datetime, author: str, text: str) -> str:
    return _digest(source, chat_key, timestamp.astimezone(UTC).isoformat(), author, text, size=16)


def session_id(source: str, chat_key: str, start: datetime) -> str:
    return f"{source}-{chat_hash(chat_key)}-{start.astimezone(UTC):%Y%m%dT%H%M%S}"


def sessionize(
    source: str, chat_key: str, messages: Iterable[RawMessage], gap: timedelta
) -> Iterator[tuple[str, RawMessage]]:
    current = ""
    previous: datetime | None = None
    for message in messages:
        if previous is None or message.timestamp - previous > gap:
            current = session_id(source, chat_key, message.timestamp)
        previous = message.timestamp
        yield current, message

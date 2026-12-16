from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class Kind(StrEnum):
    TEXT = "text"
    MEDIA = "media"
    SYSTEM = "system"


@dataclass(slots=True)
class RawMessage:
    timestamp: datetime
    author: str
    text: str
    kind: Kind = Kind.TEXT
    aliases: tuple[str, ...] = ()


@dataclass(slots=True)
class RawChat:
    key: str
    name: str
    messages: list[RawMessage] = field(default_factory=list)

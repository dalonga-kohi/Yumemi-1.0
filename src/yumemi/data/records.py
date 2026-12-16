from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Any, Self


class Role(StrEnum):
    USER = "user"
    OTHER = "other"
    MODEL = "model"


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    source: str
    meta: dict[str, Any] = field(default_factory=dict)

    def with_text(self, text: str) -> Self:
        return replace(self, text=text)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(id=data["id"], text=data["text"], source=data["source"], meta=data.get("meta", {}))


@dataclass(frozen=True, slots=True)
class ChatMessage:
    id: str
    session_id: str
    timestamp: datetime
    author: str
    role: Role
    text: str
    source: str
    meta: dict[str, Any] = field(default_factory=dict)

    def with_text(self, text: str) -> Self:
        return replace(self, text=text)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        data["role"] = self.role.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(
            id=data["id"],
            session_id=data["session_id"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            author=data["author"],
            role=Role(data["role"]),
            text=data["text"],
            source=data["source"],
            meta=data.get("meta", {}),
        )


@dataclass(frozen=True, slots=True)
class Probe:
    id: str
    kind: str
    prompt: str
    answers: tuple[str, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["answers"] = list(self.answers)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(id=data["id"], kind=data["kind"], prompt=data["prompt"], answers=tuple(data["answers"]),
                   meta=data.get("meta", {}))


Record = Document | ChatMessage

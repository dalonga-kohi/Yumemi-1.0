from collections.abc import Iterable, Iterator
from datetime import timedelta
from operator import attrgetter
from pathlib import Path

from yumemi.data.context import SourceContext
from yumemi.data.ingest.model import Kind, RawChat, RawMessage
from yumemi.data.ingest.names import UserNames
from yumemi.data.ingest.scan import FileScan
from yumemi.data.ingest.sessions import message_id, sessionize
from yumemi.data.ingest.zone import Zone
from yumemi.data.records import ChatMessage, Role
from yumemi.tracing import tracer


def find_files(path: Path, patterns: Iterable[str], label: str) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"{label}: {path} does not exist")
    found = sorted({match for pattern in patterns for match in path.rglob(pattern) if match.is_file()})
    if not found:
        raise FileNotFoundError(f"{label}: no {', '.join(patterns)} files under {path}")
    return found


class ChatExport:
    name: str
    patterns: tuple[str, ...]

    def __init__(
        self,
        path: str | Path,
        user: str | Iterable[str],
        session_gap_minutes: float = 120,
        drop_media: bool = True,
        drop_system: bool = True,
        timezone: str | None = None,
    ):
        self.path = Path(path)
        self.users = UserNames(user)
        self.gap = timedelta(minutes=session_gap_minutes)
        self.drop_media = drop_media
        self.drop_system = drop_system
        self.zone = Zone(timezone)

    def files(self) -> list[Path]:
        return find_files(self.path, self.patterns, self.name)

    def groups(self, files: list[Path]) -> Iterator[list[Path]]:
        for file in files:
            yield [file]

    def read_file(self, path: Path, scan: FileScan) -> Iterator[RawChat]:
        raise NotImplementedError

    def messages(self, ctx: SourceContext | None = None) -> Iterator[ChatMessage]:
        for group in self.groups(self.files()):
            merged: dict[str, RawChat] = {}
            for path in group:
                scan = FileScan(self.name, path)
                for chat in self.read_file(path, scan):
                    scan.messages += len(chat.messages)
                    target = merged.setdefault(chat.key, RawChat(chat.key, chat.name))
                    target.messages.extend(chat.messages)
                scan.finish()
            for chat in merged.values():
                yield from self._emit(chat)

    def _emit(self, chat: RawChat) -> Iterator[ChatMessage]:
        trace = tracer()
        prefix = f"ingest.{self.name}"
        ordered = sorted(chat.messages, key=attrgetter("timestamp"))
        trace.count(f"{prefix}.parsed", len(ordered))
        active = (raw for raw in ordered if not self._dropped_system(raw, prefix))
        for session, raw in sessionize(self.name, chat.key, active, self.gap):
            if raw.kind is Kind.MEDIA and self.drop_media:
                trace.count(f"{prefix}.dropped_media")
                continue
            text = raw.text.rstrip()
            if not text:
                trace.count(f"{prefix}.dropped_empty")
                continue
            role = Role.USER if self.users.matches(raw.author, *raw.aliases) else Role.OTHER
            trace.count(f"{prefix}.kept")
            trace.count(f"{prefix}.role.{role.value}")
            yield ChatMessage(
                id=message_id(self.name, chat.key, raw.timestamp, raw.author, text),
                session_id=session,
                timestamp=raw.timestamp,
                author=raw.author,
                role=role,
                text=text,
                source=self.name,
                meta={"chat": chat.name},
            )

    def _dropped_system(self, raw: RawMessage, prefix: str) -> bool:
        if raw.kind is Kind.SYSTEM and self.drop_system:
            tracer().count(f"{prefix}.dropped_system")
            return True
        return False

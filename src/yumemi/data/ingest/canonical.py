import gzip
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import IO

import orjson

from yumemi.data.context import SourceContext
from yumemi.data.ingest.base import find_files
from yumemi.data.ingest.names import UserNames
from yumemi.data.ingest.scan import FileScan
from yumemi.data.ingest.zone import Zone
from yumemi.data.records import ChatMessage, Role
from yumemi.data.sources.base import chat_sources
from yumemi.tracing import tracer


def _open(path: Path) -> IO[bytes]:
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


@chat_sources.register("canonical")
class CanonicalExport:
    name = "canonical"
    patterns = ("*.jsonl", "*.jsonl.gz")

    def __init__(self, path: str | Path, user: str | Iterable[str] | None = None, timezone: str | None = None):
        self.path = Path(path)
        self.users = UserNames(user) if user is not None else None
        self.zone = Zone(timezone) if timezone else None

    def messages(self, ctx: SourceContext | None = None) -> Iterator[ChatMessage]:
        trace = tracer()
        for path in find_files(self.path, self.patterns, self.name):
            scan = FileScan(self.name, path)
            with _open(path) as handle:
                for number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        message = ChatMessage.from_dict(orjson.loads(line))
                    except (orjson.JSONDecodeError, KeyError, ValueError, TypeError):
                        scan.bad_line(number, line.decode(errors="replace").rstrip())
                        continue
                    scan.messages += 1
                    message = self._adjusted(message)
                    trace.count("ingest.canonical.parsed")
                    trace.count(f"ingest.canonical.role.{message.role.value}")
                    yield message
            scan.finish()

    def _adjusted(self, message: ChatMessage) -> ChatMessage:
        if self.zone is not None:
            message = replace(message, timestamp=self.zone.convert(message.timestamp))
        if self.users is None or message.role is Role.MODEL:
            return message
        return replace(message, role=Role.USER if self.users.matches(message.author) else Role.OTHER)

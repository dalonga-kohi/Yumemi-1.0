from collections.abc import Iterator
from typing import Protocol

from yumemi.data.context import SourceContext
from yumemi.data.records import ChatMessage, Document, Probe
from yumemi.registry import Registry


class TextSource(Protocol):
    name: str

    def documents(self, ctx: SourceContext) -> Iterator[Document]: ...


class ChatSource(Protocol):
    name: str

    def messages(self, ctx: SourceContext) -> Iterator[ChatMessage]: ...


class ProbeSource(Protocol):
    name: str

    def probes(self, ctx: SourceContext) -> Iterator[Probe]: ...


text_sources: Registry[TextSource] = Registry("text_sources")
chat_sources: Registry[ChatSource] = Registry("chat_sources")
probe_sources: Registry[ProbeSource] = Registry("probe_sources")

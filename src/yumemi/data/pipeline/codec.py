from collections.abc import Iterator
from pathlib import Path

from yumemi.data.jsonl import read_jsonl
from yumemi.data.records import ChatMessage, Document, Record

_TYPES: dict[str, type[Document] | type[ChatMessage]] = {"text": Document, "chat": ChatMessage}


def read_records(path: Path, kind: str) -> Iterator[Record]:
    decode = _TYPES[kind].from_dict
    for row in read_jsonl(path):
        yield decode(row)


def read_many(paths: list[Path], kind: str) -> Iterator[Record]:
    for path in paths:
        yield from read_records(path, kind)

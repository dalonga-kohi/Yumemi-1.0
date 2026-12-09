import gzip
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import orjson


def _open(path: Path, mode: str) -> IO[bytes]:
    if path.suffix == ".gz":
        return gzip.open(path, mode, compresslevel=6)
    return path.open(mode)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with _open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                yield orjson.loads(line)


@contextmanager
def atomic_jsonl_writer(path: Path) -> Iterator["JsonlWriter"]:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    writer = JsonlWriter(_open(partial, "wb"))
    try:
        yield writer
    except BaseException:
        writer.close()
        partial.unlink(missing_ok=True)
        raise
    writer.close()
    os.replace(partial, path)


class JsonlWriter:
    def __init__(self, handle: IO[bytes]):
        self._handle = handle
        self.count = 0

    def write(self, record: dict[str, Any]) -> None:
        self._handle.write(orjson.dumps(record, default=str) + b"\n")
        self.count += 1

    def close(self) -> None:
        self._handle.close()


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    with atomic_jsonl_writer(path) as writer:
        for record in records:
            writer.write(record)
    return writer.count

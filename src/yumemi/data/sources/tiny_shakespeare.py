from collections.abc import Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from yumemi.data.context import SourceContext
from yumemi.data.records import Document
from yumemi.data.sources.base import text_sources
from yumemi.tracing import Level, tracer

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tracer().span("sources.download", url=URL) as span:
        with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
            pending_path = Path(pending.name)
        try:
            with requests.get(URL, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                with pending_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        file.write(chunk)
                    span["bytes"] = file.tell()
            with suppress(FileExistsError):
                pending_path.rename(path)
        finally:
            pending_path.unlink(missing_ok=True)


def _blocks(lines: Iterable[str]) -> Iterator[str]:
    block: list[str] = []
    for line in lines:
        if line.strip():
            block.append(line.rstrip("\n"))
        elif block:
            yield "\n".join(block)
            block.clear()
    if block:
        yield "\n".join(block)


def _pack(blocks: Iterable[str], chunk_chars: int) -> Iterator[str]:
    chunk: list[str] = []
    size = 0
    for block in blocks:
        if chunk and size + 2 + len(block) > chunk_chars:
            yield "\n\n".join(chunk)
            chunk.clear()
            size = 0
        size += len(block) + (2 if chunk else 0)
        chunk.append(block)
    if chunk:
        yield "\n\n".join(chunk)


@text_sources.register("tiny_shakespeare")
@dataclass(frozen=True, slots=True)
class TinyShakespeare:
    chunk_chars: int = 2000
    name = "tiny_shakespeare"

    def __post_init__(self) -> None:
        if self.chunk_chars <= 0:
            raise ValueError("chunk_chars must be positive")

    def documents(self, ctx: SourceContext) -> Iterator[Document]:
        path = ctx.cache_dir / "tiny_shakespeare.txt"
        if not path.is_file():
            if ctx.offline:
                raise FileNotFoundError(f"Tiny Shakespeare is not cached at {path}")
            _download(path)
        trace = tracer()
        with path.open(encoding="utf-8") as file:
            trace.event("sources.file", Level.DEBUG, source=self.name, file=path.name)
            trace.count("sources.files")
            for index, text in enumerate(_pack(_blocks(file), self.chunk_chars)):
                document = Document(id=f"{self.name}:{index}", text=text, source=self.name)
                trace.count("sources.docs")
                trace.count("sources.chars", len(text))
                if trace.enabled(Level.TRACE):
                    trace.sample("documents", document.to_dict(), Level.TRACE)
                yield document

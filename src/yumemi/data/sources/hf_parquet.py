from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from random import Random
from typing import Any, Literal
from urllib.parse import quote

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.utils import tqdm, validate_repo_id

from yumemi.data.context import SourceContext
from yumemi.data.records import Document
from yumemi.data.sources.base import text_sources
from yumemi.tracing import Level, tracer


class _SilentProgress(tqdm):
    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


@dataclass(frozen=True, slots=True)
class ParquetRepo:
    ctx: SourceContext
    repo_id: str
    revision: str | None = None

    @property
    def directory(self) -> Path:
        repo = quote(self.repo_id, safe="")
        revision = quote(self.revision or "main", safe="")
        return self.ctx.cache_dir / "hf" / f"dataset-{repo}" / f"revision-{revision}"

    def files(self, pattern: str) -> list[str]:
        if self.ctx.offline:
            paths = (
                path.relative_to(self.directory).as_posix()
                for path in self.directory.rglob("*.parquet")
                if path.is_file()
            )
        else:
            paths = iter(list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision))
        return sorted(path for path in paths if path.endswith(".parquet") and fnmatchcase(path, pattern))

    def _download(self, filename: str) -> Path:
        path = self.directory / filename
        if path.is_file():
            return path
        if self.ctx.offline:
            raise FileNotFoundError(f"Parquet input is not cached at {path}")
        with tracer().span("sources.download", repo=self.repo_id, revision=self.revision, file=filename) as span:
            path = Path(hf_hub_download(
                self.repo_id,
                filename,
                repo_type="dataset",
                revision=self.revision,
                local_dir=self.directory,
                cache_dir=self.ctx.cache_dir / "hf",
                tqdm_class=_SilentProgress,
            ))
            span["bytes"] = path.stat().st_size
        return path

    def rows(
        self,
        filename: str,
        columns: Sequence[str],
        batch_rows: int = 256,
        delete_after_read: bool = False,
    ) -> Iterator[dict[str, Any]]:
        path = self._download(filename)
        trace = tracer()
        try:
            with pq.ParquetFile(path) as file:
                if missing := set(columns).difference(file.schema_arrow.names):
                    raise ValueError(f"{self.repo_id}/{filename}: missing columns {sorted(missing)}")
                trace.event("sources.file", Level.DEBUG, repo=self.repo_id, revision=self.revision, file=filename)
                trace.count("sources.files")
                for batch in file.iter_batches(batch_size=batch_rows, columns=columns):
                    yield from batch.to_pylist()
        finally:
            if delete_after_read:
                path.unlink(missing_ok=True)


def _render_messages(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


@text_sources.register("hf_parquet")
@dataclass(frozen=True, slots=True)
class HFParquet:
    repo_id: str
    data_files: str
    revision: str | None = None
    text_field: str = "text"
    format: Literal["text", "chat_messages"] = "text"
    meta_fields: Sequence[str] = ()
    max_docs: int | None = None
    max_chars: int | None = None
    shuffle_files: bool = False
    delete_after_read: bool = False
    batch_rows: int = 256
    name = "hf_parquet"

    def __post_init__(self) -> None:
        validate_repo_id(self.repo_id)
        if self.format not in ("text", "chat_messages"):
            raise ValueError(f"Unknown text format {self.format!r}")
        if self.batch_rows <= 0:
            raise ValueError("batch_rows must be positive")
        for field in ("max_docs", "max_chars"):
            value = getattr(self, field)
            if value is not None and value < 0:
                raise ValueError(f"{field} must be non-negative")

    def documents(self, ctx: SourceContext) -> Iterator[Document]:
        if self.max_docs == 0 or self.max_chars == 0:
            return
        repo = ParquetRepo(ctx, self.repo_id, self.revision)
        files = repo.files(self.data_files)
        if not files:
            location = "cached in" if ctx.offline else "found in"
            raise FileNotFoundError(f"No parquet files matching {self.data_files!r} {location} {self.repo_id}")
        if self.shuffle_files:
            Random(ctx.seed).shuffle(files)

        columns = list(dict.fromkeys((self.text_field, *self.meta_fields)))
        trace = tracer()
        docs = chars = 0
        for filename in files:
            rows = repo.rows(filename, columns, self.batch_rows, self.delete_after_read)
            with closing(rows):
                for index, row in enumerate(rows):
                    value = row[self.text_field]
                    if not value:
                        continue
                    text = _render_messages(value) if self.format == "chat_messages" else value
                    if self.max_chars is not None and chars + len(text) > self.max_chars:
                        return
                    doc = Document(
                        id=f"{self.repo_id}@{self.revision or 'main'}/{filename}:{index}",
                        text=text,
                        source=self.name,
                        meta={field: row[field] for field in self.meta_fields},
                    )
                    docs += 1
                    chars += len(text)
                    trace.count("sources.docs")
                    trace.count("sources.chars", len(text))
                    if trace.enabled(Level.TRACE):
                        trace.sample("documents", doc.to_dict(), Level.TRACE)
                    yield doc
                    if docs == self.max_docs or chars == self.max_chars:
                        return

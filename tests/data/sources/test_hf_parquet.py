from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from yumemi.data.context import SourceContext
from yumemi.data.sources.base import TextSource, text_sources

if TYPE_CHECKING:
    from conftest import FakeHub

REPO = "example/corpus"


def _source(**params: Any) -> TextSource:
    return text_sources.build({
        "kind": "hf_parquet",
        "params": {"repo_id": REPO, "data_files": "sample/*.parquet", **params},
    })


def test_streams_selected_columns_and_reuses_cached_shards(
    hub: "FakeHub", tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = [
        {"body": "Hello", "score": 4, "ignored": "extra"},
        {"body": None, "score": 3, "ignored": "extra"},
        {"body": "World", "score": 2, "ignored": "extra"},
    ]
    hub.add(REPO, "sample/b.parquet", table, revision="v1")
    hub.add(REPO, "sample/a.parquet", table, revision="v1")
    hub.add(REPO, "full/a.parquet", table, revision="v1")
    requests: list[tuple[int, Sequence[str]]] = []
    iter_batches = pq.ParquetFile.iter_batches

    def read_batches(file: pq.ParquetFile, *, batch_size: int, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        requests.append((batch_size, columns))
        return iter_batches(file, batch_size=batch_size, columns=columns)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", read_batches)
    ctx = SourceContext(tmp_path / "cache")
    source = _source(revision="v1", text_field="body", meta_fields=["score"], max_docs=2, batch_rows=1)
    docs = list(source.documents(ctx))
    assert [doc.text for doc in docs] == ["Hello", "World"]
    assert [doc.meta for doc in docs] == [{"score": 4}, {"score": 2}]
    assert [doc.id for doc in docs] == [f"{REPO}@v1/sample/a.parquet:0", f"{REPO}@v1/sample/a.parquet:2"]
    assert requests == [(1, ["body", "score"])]
    assert list(source.documents(ctx)) == docs
    assert list(source.documents(replace(ctx, offline=True))) == docs
    assert hub.listings == [(REPO, "v1"), (REPO, "v1")]
    assert hub.downloads == [(REPO, "v1", "sample/a.parquet")]
    with pytest.raises(FileNotFoundError, match="cached"):
        list(_source(revision="v2").documents(replace(ctx, offline=True)))


def test_seeded_file_order_and_character_budget(hub: "FakeHub", tmp_path: Path) -> None:
    names = [f"sample/{letter}.parquet" for letter in "abcde"]
    for index, name in enumerate(names):
        hub.add(REPO, name, [{"text": str(index)}, {"text": "longer text"}])
    ctx = SourceContext(tmp_path / "cache", seed=7)
    expected = names.copy()
    Random(ctx.seed).shuffle(expected)
    source = _source(shuffle_files=True, max_chars=5)
    docs = list(source.documents(ctx))
    assert [doc.id for doc in docs] == [f"{REPO}@main/{expected[0]}:0"]
    assert hub.downloads == [(REPO, None, expected[0])]
    shuffled = list(_source(shuffle_files=True).documents(ctx))
    assert [doc.id for doc in shuffled[::2]] == [f"{REPO}@main/{name}:0" for name in expected]


def test_renders_chat_and_deletes_shard_on_close(hub: "FakeHub", tmp_path: Path) -> None:
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    hub.add(REPO, "sample/chat.parquet", [{"messages": messages, "category": "chat"}] * 2)
    ctx = SourceContext(tmp_path / "cache")
    source = _source(format="chat_messages", text_field="messages", meta_fields=["category"], delete_after_read=True)
    with closing(source.documents(ctx)) as docs:
        doc = next(docs)
        assert doc.text == "user: Hi\nassistant: Hello!"
        assert doc.meta == {"category": "chat"}
        assert list(ctx.cache_dir.rglob("*.parquet"))
    assert not list(ctx.cache_dir.rglob("*.parquet"))


def test_zero_budget_skips_hub_and_missing_columns_error(hub: "FakeHub", tmp_path: Path) -> None:
    ctx = SourceContext(tmp_path / "cache")
    assert list(_source(max_docs=0).documents(ctx)) == []
    assert list(_source(max_chars=0).documents(ctx)) == []
    assert hub.listings == []
    hub.add(REPO, "sample/part.parquet", [{"wrong_field": "example"}])
    with pytest.raises(ValueError, match=r"missing columns.*text"):
        list(_source().documents(ctx))

from io import BytesIO
from pathlib import Path
from typing import Any

import orjson
import pytest
import requests

from yumemi.data.context import SourceContext
from yumemi.data.sources import tiny_shakespeare
from yumemi.data.sources.base import text_sources
from yumemi.tracing import Level, run


def test_download_pack_cache_and_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"A:\r\nHello\r\n\r\nB:\r\nHi\r\n\r\nC:\r\nAn oversized speaker turn.\r\nAnother line.\r\n"
    downloads: list[str] = []

    def get(url: str, **_kwargs: Any) -> requests.Response:
        downloads.append(url)
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload)
        return response

    monkeypatch.setattr(tiny_shakespeare.requests, "get", get)
    cache = tmp_path / "cache"
    source = text_sources.build({"kind": "tiny_shakespeare", "params": {"chunk_chars": 16}})
    with run("shakespeare", tmp_path / "runs", Level.TRACE, resource_interval_s=None) as trace:
        docs = list(source.documents(SourceContext(cache)))
    assert [doc.text for doc in docs] == ["A:\nHello\n\nB:\nHi", "C:\nAn oversized speaker turn.\nAnother line."]
    assert docs == list(source.documents(SourceContext(cache, offline=True)))
    assert docs == list(source.documents(SourceContext(cache)))
    assert downloads == [tiny_shakespeare.URL]
    assert trace.summary()["counters"] == {
        "sources.chars": sum(len(doc.text) for doc in docs),
        "sources.docs": 2,
        "sources.files": 1,
    }
    assert trace.summary()["samples_seen"] == {"documents": 2}
    events = [orjson.loads(line) for line in (trace.dir / "events.jsonl").read_bytes().splitlines()]
    download = next(event for event in events if event["kind"] == "span.end")
    assert download["bytes"] == len(payload)
    assert download["duration_s"] >= 0
    assert any(event["kind"] == "sources.file" and event["level"] == "DEBUG" for event in events)


def test_offline_cache_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_request(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Offline Tiny Shakespeare attempted a network request")

    monkeypatch.setattr(tiny_shakespeare.requests, "get", unexpected_request)
    source = text_sources.build({"kind": "tiny_shakespeare"})
    with pytest.raises(FileNotFoundError, match="not cached"):
        list(source.documents(SourceContext(tmp_path, offline=True)))

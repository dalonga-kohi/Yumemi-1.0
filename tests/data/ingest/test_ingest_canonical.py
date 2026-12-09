import gzip
import json

from ingest_helpers import FIXTURES, traced

from yumemi.data.ingest.canonical import CanonicalExport
from yumemi.data.records import Role
from yumemi.data.sources.base import chat_sources


def test_registered():
    assert "canonical" in chat_sources.kinds()


def test_pass_through_keeps_roles_and_counts_bad_lines(tmp_path):
    messages, counters, _ = traced(tmp_path, CanonicalExport, path=FIXTURES / "canonical.jsonl")
    assert [(m.id, m.role, m.text) for m in messages] == [
        ("a1", Role.OTHER, "hej xd"),
        ("a2", Role.USER, "cześć"),
        ("a4", Role.MODEL, "hmm"),
    ]
    assert counters["ingest.canonical.bad_lines"] == 2
    assert counters["ingest.canonical.parsed"] == 3


def test_user_param_reassigns_roles_but_never_touches_model(tmp_path):
    messages, _, _ = traced(tmp_path, CanonicalExport, path=FIXTURES / "canonical.jsonl", user="sebastian")
    assert [m.role for m in messages] == [Role.USER, Role.OTHER, Role.MODEL]


def test_timezone_param_converts_timestamps():
    messages = list(CanonicalExport(path=FIXTURES / "canonical.jsonl", timezone="+02:00").messages(None))
    assert messages[0].timestamp.utcoffset().total_seconds() == 7200
    assert messages[0].timestamp.hour == 22


def test_roundtrips_to_dict_and_reads_gzip_directory(tmp_path):
    original = list(CanonicalExport(path=FIXTURES / "canonical.jsonl").messages(None))
    with gzip.open(tmp_path / "log.jsonl.gz", "wt", encoding="utf-8") as handle:
        for message in original:
            handle.write(json.dumps(message.to_dict(), ensure_ascii=False) + "\n")
    assert list(CanonicalExport(path=tmp_path).messages(None)) == original

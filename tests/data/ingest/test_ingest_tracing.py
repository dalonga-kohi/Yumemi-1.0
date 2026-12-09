from ingest_helpers import FIXTURES, load, traced

from yumemi.data.ingest.whatsapp import WhatsAppExport
from yumemi.data.jsonl import read_jsonl


def test_file_event_and_bad_line_samples_are_recorded(tmp_path):
    path = FIXTURES / "Czat WhatsApp z Ania.txt"
    messages, _, run_dir = traced(tmp_path, WhatsAppExport, path=path, user="Sebastian")
    assert len(messages) == 6
    [event] = [e for e in read_jsonl(run_dir / "events.jsonl") if e["kind"] == "ingest.file"]
    assert event["level"] == "DEBUG"
    assert event["source"] == "whatsapp"
    assert event["path"] == str(path)
    assert event["messages"] == 10
    assert event["bad_lines"] == 1
    [sample] = list(read_jsonl(run_dir / "samples" / "ingest.whatsapp.bad_lines.jsonl"))
    assert sample["line"] == 12
    assert sample["text"].startswith("31.02.2026")


def test_junk_before_first_header_is_counted_not_fatal(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("zalogowano\n\n9.12.2026, 20:23 - A: hej\ncontinuation\n", encoding="utf-8")
    messages, counters, run_dir = traced(tmp_path, WhatsAppExport, path=path, user="A")
    assert [m.text for m in messages] == ["hej\ncontinuation"]
    assert counters["ingest.whatsapp.bad_lines"] == 1
    [sample] = list(read_jsonl(run_dir / "samples" / "ingest.whatsapp.bad_lines.jsonl"))
    assert sample["line"] == 1


def test_works_without_an_active_run(tmp_path):
    assert load(WhatsAppExport, path=FIXTURES / "Czat WhatsApp z Ania.txt", user="Sebastian")

from pathlib import Path

from yumemi.tracing import Level, tracer

SAMPLE_CHARS = 200


class FileScan:
    def __init__(self, source: str, path: Path):
        self.source = source
        self.path = path
        self.bad_lines = 0
        self.messages = 0

    def bad_line(self, number: int, text: str) -> None:
        self.bad_lines += 1
        trace = tracer()
        trace.count(f"ingest.{self.source}.bad_lines")
        trace.sample(
            f"ingest.{self.source}.bad_lines",
            {"file": str(self.path), "line": number, "text": text[:SAMPLE_CHARS]},
            Level.TRACE,
        )

    def finish(self) -> None:
        tracer().event(
            "ingest.file", Level.DEBUG, source=self.source, path=str(self.path),
            messages=self.messages, bad_lines=self.bad_lines,
        )

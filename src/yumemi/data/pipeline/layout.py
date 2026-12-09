from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DatasetLayout:
    root: Path

    def raw(self, corpus: str, index: int, kind: str) -> Path:
        return self.root / "raw" / corpus / f"{index:02d}_{kind}.jsonl.gz"

    def raw_files(self, corpus: str) -> list[Path]:
        return sorted((self.root / "raw" / corpus).glob("*.jsonl.gz"))

    def processed(self, corpus: str) -> Path:
        return self.root / "processed" / f"{corpus}.jsonl.gz"

    def split(self, corpus: str, split: str) -> Path:
        return self.root / "splits" / corpus / f"{split}.jsonl.gz"

    def split_index(self, corpus: str) -> Path:
        return self.root / "splits" / corpus / "index.txt"

    def split_names(self, corpus: str) -> list[str]:
        index = self.split_index(corpus)
        return index.read_text().split(",") if index.exists() else []

    def tokens(self, corpus: str, split: str) -> Path:
        return self.root / "tokens" / corpus / split

    @property
    def tokenizer(self) -> Path:
        return self.root / "tokenizer"

    def probes(self, name: str) -> Path:
        return self.root / "probes" / f"{name}.jsonl"

    @property
    def report(self) -> Path:
        return self.root / "report.json"

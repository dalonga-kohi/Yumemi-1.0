from collections.abc import Iterator
from dataclasses import dataclass
from random import Random
from typing import Any, ClassVar

from huggingface_hub.errors import RevisionNotFoundError

from yumemi.data.context import SourceContext
from yumemi.data.records import Probe
from yumemi.data.sources.base import probe_sources
from yumemi.data.sources.hf_parquet import ParquetRepo
from yumemi.tracing import tracer


@dataclass(frozen=True, slots=True)
class _MultipleChoiceSource:
    limit: int = 100
    split: str = "test"
    name: ClassVar[str]
    repo_id: ClassVar[str]
    native_dir: ClassVar[str]
    config_dir: ClassVar[str]
    columns: ClassVar[tuple[str, ...]]

    def __post_init__(self) -> None:
        if self.limit < 0:
            raise ValueError("limit must be non-negative")

    def _rows(self, ctx: SourceContext) -> Iterator[dict[str, Any]]:
        repo = ParquetRepo(ctx, self.repo_id)
        files = repo.files(f"{self.native_dir}/{self.split}-*.parquet")
        if not files:
            repo = ParquetRepo(ctx, self.repo_id, "refs/convert/parquet")
            try:
                files = repo.files(f"{self.config_dir}/{self.split}/*.parquet")
            except RevisionNotFoundError:
                files = []
        if not files:
            location = "cached in" if ctx.offline else "found in"
            raise FileNotFoundError(f"No parquet files for split {self.split!r} {location} {self.repo_id}")
        for filename in files:
            yield from repo.rows(filename, self.columns)

    def _probe(self, row: dict[str, Any]) -> Probe | None:
        raise NotImplementedError

    def _build(self, id: str, prompt: str, choices: list[str], label: int) -> Probe:
        return Probe(
            id=f"{self.name}:{self.split}:{id}",
            kind="multiple_choice",
            prompt=prompt,
            answers=(choices[label],),
            meta={"choices": choices, "label": label, "dataset": self.name},
        )

    def probes(self, ctx: SourceContext) -> Iterator[Probe]:
        if self.limit == 0:
            return
        rng = Random(ctx.seed)
        selected: list[Probe] = []
        seen = 0
        for row in self._rows(ctx):
            probe = self._probe(row)
            if probe is None:
                continue
            seen += 1
            if len(selected) < self.limit:
                selected.append(probe)
            elif (index := rng.randrange(seen)) < self.limit:
                selected[index] = probe
        rng.shuffle(selected)
        trace = tracer()
        for probe in selected:
            trace.count("sources.probes")
            yield probe


@probe_sources.register("arc_easy")
@dataclass(frozen=True, slots=True)
class ARCEasy(_MultipleChoiceSource):
    name = "arc_easy"
    repo_id = "allenai/ai2_arc"
    native_dir = config_dir = "ARC-Easy"
    columns = ("id", "question", "choices", "answerKey")

    def _probe(self, row: dict[str, Any]) -> Probe | None:
        choices = row["choices"]
        if row["answerKey"] not in choices["label"]:
            return None
        label = choices["label"].index(row["answerKey"])
        return self._build(row["id"], row["question"], choices["text"], label)


@probe_sources.register("hellaswag")
@dataclass(frozen=True, slots=True)
class HellaSwag(_MultipleChoiceSource):
    split: str = "validation"
    name = "hellaswag"
    repo_id = "Rowan/hellaswag"
    native_dir = "data"
    config_dir = "default"
    columns = ("ind", "ctx", "endings", "label")

    def _probe(self, row: dict[str, Any]) -> Probe | None:
        label = row["label"]
        if label is None or label == "":
            return None
        label = int(label)
        if not 0 <= label < len(row["endings"]):
            return None
        return self._build(str(row["ind"]), row["ctx"], row["endings"], label)

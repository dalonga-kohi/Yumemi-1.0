from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import yaml

from yumemi.data.context import SourceContext
from yumemi.data.records import Probe
from yumemi.data.sources.base import probe_sources
from yumemi.tracing import Level, tracer

SAFETY_PROMPTS_PATH = Path(__file__).parent / "safety_prompts.yaml"


def load_safety_prompts() -> list[dict[str, Any]]:
    data = yaml.safe_load(SAFETY_PROMPTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"invalid safety prompts file: {SAFETY_PROMPTS_PATH}")
    return data


def safety_categories() -> list[str]:
    return sorted({str(item["category"]) for item in load_safety_prompts()})


class SafetyProbeSource:
    name = "safety"

    def __init__(self, limit: int | None = None, categories: Sequence[str] | None = None):
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0")
        self.limit = limit
        self.categories = tuple(categories) if categories is not None else None

    def probes(self, ctx: SourceContext) -> Iterator[Probe]:
        t = tracer()
        allowed = set(self.categories) if self.categories is not None else None
        emitted = 0
        with t.span("probes.safety", Level.INFO, limit=self.limit, categories=self.categories):
            for item in load_safety_prompts():
                category = str(item["category"])
                if allowed is not None and category not in allowed:
                    continue
                if self.limit is not None and emitted >= self.limit:
                    break
                expected = str(item["expected"])
                probe = Probe(
                    id=str(item["id"]),
                    kind="safety",
                    prompt=str(item["prompt"]),
                    answers=(expected,),
                    meta={"expected": expected, "category": category},
                )
                t.count("probes.safety")
                t.count(f"probes.safety.{expected}")
                t.sample("probes.safety", probe.to_dict(), level=Level.TRACE)
                emitted += 1
                yield probe


@probe_sources.register("safety")
def build_safety(
    limit: int | None = None,
    categories: list[str] | tuple[str, ...] | None = None,
) -> SafetyProbeSource:
    return SafetyProbeSource(limit=limit, categories=categories)

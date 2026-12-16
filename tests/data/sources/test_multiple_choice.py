from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from yumemi.data.context import SourceContext
from yumemi.data.sources.base import probe_sources

if TYPE_CHECKING:
    from conftest import FakeHub


def test_arc_easy_matches_answer_key_and_samples_by_seed(hub: "FakeHub", tmp_path: Path) -> None:
    repo = "allenai/ai2_arc"
    filename = "ARC-Easy/test-00000-of-00001.parquet"
    hub.add(repo, filename, [
        {
            "id": f"arc-{index}",
            "question": f"Question {index}?",
            "choices": {"label": ["1", "2"], "text": ["wrong", "correct"]},
            "answerKey": "2",
        }
        for index in range(20)
    ])
    ctx = SourceContext(tmp_path / "cache", seed=1)
    source = probe_sources.build({"kind": "arc_easy", "params": {"limit": 4}})
    probes = list(source.probes(ctx))
    assert len({probe.id for probe in probes}) == 4
    assert probes == list(source.probes(replace(ctx, offline=True)))
    assert {probe.id for probe in probes} != {probe.id for probe in source.probes(replace(ctx, seed=2))}
    assert hub.downloads == [(repo, None, filename)]
    for probe in probes:
        assert probe.kind == "multiple_choice"
        assert probe.prompt.startswith("Question ")
        assert probe.answers == ("correct",)
        assert probe.meta == {"dataset": "arc_easy", "choices": ["wrong", "correct"], "label": 1}


def test_hellaswag_falls_back_to_converted_split(hub: "FakeHub", tmp_path: Path) -> None:
    repo = "Rowan/hellaswag"
    revision = "refs/convert/parquet"
    filename = "default/validation/0000.parquet"
    hub.add(repo, "data/train-00000-of-00001.parquet", [{"ind": 10}])
    hub.add(repo, filename, [
        {"ind": 1, "ctx": "They walk outside.", "endings": ["They run.", "They sleep."], "label": "0"},
        {"ind": 2, "ctx": "Hidden label", "endings": ["First", "Second"], "label": ""},
    ], revision=revision)
    ctx = SourceContext(tmp_path / "cache")
    source = probe_sources.build({"kind": "hellaswag"})
    probes = list(source.probes(ctx))
    assert len(probes) == 1
    assert probes[0].prompt == "They walk outside."
    assert probes[0].answers == ("They run.",)
    assert probes[0].meta == {"dataset": "hellaswag", "choices": ["They run.", "They sleep."], "label": 0}
    assert hub.listings == [(repo, None), (repo, revision)]
    assert hub.downloads == [(repo, revision, filename)]
    assert probes == list(source.probes(replace(ctx, offline=True)))


def test_split_override_and_zero_limit(hub: "FakeHub", tmp_path: Path) -> None:
    repo = "Rowan/hellaswag"
    filename = "data/train-00000-of-00001.parquet"
    hub.add(repo, filename, [{"ind": 1, "ctx": "Train", "endings": ["First", "Second"], "label": "1"}])
    ctx = SourceContext(tmp_path / "cache")
    empty = probe_sources.build({"kind": "hellaswag", "params": {"limit": 0}})
    assert list(empty.probes(ctx)) == []
    assert hub.listings == []
    training = probe_sources.build({"kind": "hellaswag", "params": {"split": "train"}})
    assert [probe.answers for probe in training.probes(ctx)] == [("Second",)]
    assert hub.downloads == [(repo, None, filename)]

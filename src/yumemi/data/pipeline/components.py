import importlib

from yumemi.data.processing.base import steps
from yumemi.data.sources.base import chat_sources, probe_sources, text_sources
from yumemi.data.splits.base import splitters
from yumemi.data.tokenization import tokenizers

PACKAGES = (
    "yumemi.data.sources",
    "yumemi.data.user",
    "yumemi.data.probes",
    "yumemi.data.ingest",
    "yumemi.data.processing",
    "yumemi.data.splits",
    "yumemi.data.tokenization",
)


def load() -> None:
    for package in PACKAGES:
        importlib.import_module(package)


def catalog() -> dict[str, list[str]]:
    load()
    registries = (text_sources, chat_sources, probe_sources, steps, splitters, tokenizers)
    return {registry.name: registry.kinds() for registry in registries}

from dataclasses import dataclass
from pathlib import Path

from yumemi.paths import cache_dir


@dataclass(frozen=True, slots=True)
class SourceContext:
    cache_dir: Path
    seed: int = 1337
    offline: bool = False

    @classmethod
    def default(cls, seed: int = 1337, offline: bool = False) -> "SourceContext":
        return cls(cache_dir=cache_dir(), seed=seed, offline=offline)

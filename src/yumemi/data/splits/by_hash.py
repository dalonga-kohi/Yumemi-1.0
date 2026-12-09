import hashlib
import math
from collections.abc import Iterable
from itertools import accumulate

from yumemi.data.records import Record
from yumemi.data.splits.base import splitters


def unit_interval(key: str) -> float:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") / 2**64


@splitters.register("hash")
class HashSplitter:
    def __init__(self, fractions: dict[str, float], seed: int = 0):
        if not fractions or any(f < 0 for f in fractions.values()):
            raise ValueError(f"hash splitter: fractions must be non-empty and non-negative, got {fractions}")
        if not math.isclose(sum(fractions.values()), 1.0, abs_tol=1e-6):
            raise ValueError(f"hash splitter: fractions must sum to 1, got {sum(fractions.values())}")
        self.seed = seed
        self._names = list(fractions)
        self._bounds = list(accumulate(fractions.values()))

    def fit(self, records: Iterable[Record]) -> None:
        pass

    def assign(self, record: Record) -> str:
        point = unit_interval(f"{self.seed}:{record.id}")
        return next((name for name, bound in zip(self._names, self._bounds, strict=True) if point < bound),
                    self._names[-1])

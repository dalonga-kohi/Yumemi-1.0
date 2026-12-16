import random
from collections import defaultdict
from typing import Any


class ReservoirSampler:
    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self._rng = random.Random(seed)
        self._seen: dict[str, int] = defaultdict(int)
        self._items: dict[str, list[Any]] = defaultdict(list)

    def offer(self, channel: str, item: Any) -> None:
        self._seen[channel] += 1
        bucket = self._items[channel]
        if len(bucket) < self.capacity:
            bucket.append(item)
            return
        slot = self._rng.randrange(self._seen[channel])
        if slot < self.capacity:
            bucket[slot] = item

    def channels(self) -> dict[str, list[Any]]:
        return dict(self._items)

    def seen(self, channel: str) -> int:
        return self._seen[channel]

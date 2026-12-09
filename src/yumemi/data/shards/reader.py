from collections.abc import Iterator
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import orjson

from yumemi.data.shards.format import MANIFEST


class TokenDataset:
    def __init__(self, directory: Path):
        self.directory = directory
        self.manifest: dict[str, Any] = orjson.loads((directory / MANIFEST).read_bytes())
        self.dtype = np.dtype(self.manifest["dtype"])
        self.eos_id: int = self.manifest["eos_id"]

    @property
    def tokens(self) -> int:
        return self.manifest["tokens"]

    @cached_property
    def _shards(self) -> list[np.memmap]:
        return [np.memmap(self.directory / f"{s['name']}.bin", dtype=self.dtype, mode="r")
                for s in self.manifest["shards"]]

    @cached_property
    def _offsets(self) -> list[np.ndarray]:
        return [np.load(self.directory / f"{s['name']}.offsets.npy") for s in self.manifest["shards"]]

    def __len__(self) -> int:
        return self.manifest["docs"]

    def document(self, index: int) -> np.ndarray:
        for tokens, offsets in zip(self._shards, self._offsets, strict=True):
            if index < len(offsets):
                end = offsets[index + 1] if index + 1 < len(offsets) else len(tokens)
                return np.asarray(tokens[offsets[index]:end - 1])
            index -= len(offsets)
        raise IndexError(index)

    def documents(self) -> Iterator[np.ndarray]:
        for tokens, offsets in zip(self._shards, self._offsets, strict=True):
            ends = [*offsets[1:], len(tokens)]
            for start, end in zip(offsets, ends, strict=True):
                yield np.asarray(tokens[start:end - 1])

    def random_windows(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        usable = [i for i, s in enumerate(self._shards) if len(s) > seq_len + 1]
        if not usable:
            raise ValueError(f"{self.directory}: no shard longer than seq_len={seq_len}")
        weights = np.asarray([len(self._shards[i]) for i in usable], dtype=np.float64)
        picks = rng.choice(usable, size=batch_size, p=weights / weights.sum())
        rows = []
        for shard_index in picks:
            shard = self._shards[shard_index]
            start = int(rng.integers(0, len(shard) - seq_len - 1))
            rows.append(np.asarray(shard[start:start + seq_len + 1], dtype=np.int64))
        block = np.stack(rows)
        return block[:, :-1], block[:, 1:]

    def sequential_windows(self, seq_len: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for shard in self._shards:
            for start in range(0, len(shard) - seq_len - 1, seq_len):
                block = np.asarray(shard[start:start + seq_len + 1], dtype=np.int64)
                yield block[:-1], block[1:]

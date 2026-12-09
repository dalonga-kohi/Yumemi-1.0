import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import orjson

from yumemi.data.shards.format import MANIFEST, ShardInfo, dtype_for


class ShardWriter:
    def __init__(self, directory: Path, vocab_size: int, eos_id: int, shard_tokens: int = 2**26,
                 meta: dict[str, Any] | None = None):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.dtype = dtype_for(vocab_size)
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.shard_tokens = shard_tokens
        self.meta = meta or {}
        self.shards: list[ShardInfo] = []
        self._tokens: list[np.ndarray] = []
        self._offsets: list[int] = []
        self._buffered = 0

    def add(self, ids: list[int]) -> None:
        array = np.asarray([*ids, self.eos_id], dtype=self.dtype)
        self._offsets.append(self._buffered)
        self._tokens.append(array)
        self._buffered += len(array)
        if self._buffered >= self.shard_tokens:
            self._flush()

    def _flush(self) -> None:
        if not self._tokens:
            return
        index = len(self.shards)
        tokens = np.concatenate(self._tokens)
        offsets = np.asarray(self._offsets, dtype=np.int64)
        name = f"shard_{index:05d}"
        token_path = self.directory / f"{name}.bin"
        tokens.tofile(token_path)
        np.save(self.directory / f"{name}.offsets.npy", offsets)
        digest = hashlib.sha256(tokens.tobytes()).hexdigest()[:16]
        self.shards.append(ShardInfo(name=name, tokens=int(tokens.size), docs=int(offsets.size), sha256=digest))
        self._tokens, self._offsets, self._buffered = [], [], 0

    def close(self) -> dict[str, Any]:
        self._flush()
        manifest = {
            "dtype": np.dtype(self.dtype).name,
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "tokens": sum(s.tokens for s in self.shards),
            "docs": sum(s.docs for s in self.shards),
            "shards": [s.to_dict() for s in self.shards],
            "meta": self.meta,
        }
        (self.directory / MANIFEST).write_bytes(orjson.dumps(manifest, option=orjson.OPT_INDENT_2))
        return manifest

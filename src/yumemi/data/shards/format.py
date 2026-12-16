from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

MANIFEST = "manifest.json"


def dtype_for(vocab_size: int) -> type[np.unsignedinteger]:
    return np.uint16 if vocab_size <= 2**16 else np.uint32


@dataclass(frozen=True, slots=True)
class ShardInfo:
    name: str
    tokens: int
    docs: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

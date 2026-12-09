from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from yumemi.registry import Registry


class Tokenizer(Protocol):
    name: str
    vocab_size: int
    eos_id: int

    def encode(self, text: str) -> list[int]: ...

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def save(self, directory: Path) -> None: ...


tokenizers: Registry[Tokenizer] = Registry("tokenizers")

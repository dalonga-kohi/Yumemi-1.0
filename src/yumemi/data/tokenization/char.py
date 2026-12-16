from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Self

import orjson

from yumemi.data.tokenization.base import tokenizers

EOS = "\x03"
UNK = "\x1a"


class CharTokenizer:
    name = "char"

    def __init__(self, alphabet: Sequence[str]):
        symbols = [EOS, UNK, *(c for c in alphabet if c not in (EOS, UNK))]
        self._stoi = {c: i for i, c in enumerate(symbols)}
        self._itos = symbols
        self.vocab_size = len(symbols)
        self.eos_id = self._stoi[EOS]
        self.unk_id = self._stoi[UNK]

    @classmethod
    def fit(cls, texts: Iterable[str], min_count: int = 1, max_size: int | None = None) -> Self:
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text)
        ranked = [c for c, n in counts.most_common(max_size) if n >= min_count]
        return cls(sorted(ranked))

    @classmethod
    def load(cls, directory: Path) -> Self:
        return cls(orjson.loads((directory / "char_vocab.json").read_bytes())["alphabet"])

    def encode(self, text: str) -> list[int]:
        unk = self.unk_id
        return [self._stoi.get(c, unk) for c in text]

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._itos[i] for i in ids if i != self.eos_id)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "char_vocab.json").write_bytes(orjson.dumps({"alphabet": self._itos[2:]}))


@tokenizers.register("char")
def build_char(alphabet: str | None = None, path: str | None = None) -> CharTokenizer:
    if path:
        return CharTokenizer.load(Path(path))
    return CharTokenizer(list(alphabet or ""))

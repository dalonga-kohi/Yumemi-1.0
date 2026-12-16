from collections.abc import Sequence
from pathlib import Path
from typing import Self

from tokenizers import Tokenizer as RustTokenizer

from yumemi.data.tokenization.base import tokenizers

FILENAME = "tokenizer.json"


class HFTokenizer:
    def __init__(self, tok: RustTokenizer, name: str, eos_token: str):
        self.name = name
        self.eos_token = eos_token
        self._tok = tok
        self.vocab_size = tok.get_vocab_size(with_added_tokens=True)
        eos = tok.token_to_id(eos_token)
        if eos is None:
            raise ValueError(f"{name}: eos token {eos_token!r} not in vocab")
        self.eos_id = eos

    @classmethod
    def from_hub(cls, repo_id: str, eos_token: str, revision: str | None = None) -> Self:
        return cls(RustTokenizer.from_pretrained(repo_id, revision=revision or "main"), f"hf:{repo_id}", eos_token)

    @classmethod
    def load(cls, directory: Path, eos_token: str) -> Self:
        return cls(RustTokenizer.from_file(str(directory / FILENAME)), f"hf:{directory.name}", eos_token)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(list(texts), add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=True)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(directory / FILENAME))
        (directory / "eos_token.txt").write_text(self.eos_token, encoding="utf-8")


@tokenizers.register("hf")
def build_hf(repo_id: str = "Qwen/Qwen2.5-0.5B", eos_token: str = "<|endoftext|>",
             revision: str | None = None) -> HFTokenizer:
    return HFTokenizer.from_hub(repo_id, eos_token, revision)

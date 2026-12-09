from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer as RustTokenizer

from yumemi.data.tokenization.base import tokenizers


class HFTokenizer:
    def __init__(self, repo_id: str, eos_token: str, revision: str | None = None):
        self.name = f"hf:{repo_id}"
        self._tok = RustTokenizer.from_pretrained(repo_id, revision=revision)
        self.vocab_size = self._tok.get_vocab_size(with_added_tokens=True)
        eos = self._tok.token_to_id(eos_token)
        if eos is None:
            raise ValueError(f"{repo_id}: eos token {eos_token!r} not in vocab")
        self.eos_id = eos

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(list(texts), add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=True)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(directory / "tokenizer.json"))


@tokenizers.register("hf")
def build_hf(repo_id: str = "Qwen/Qwen2.5-0.5B", eos_token: str = "<|endoftext|>",
             revision: str | None = None) -> HFTokenizer:
    return HFTokenizer(repo_id, eos_token, revision)

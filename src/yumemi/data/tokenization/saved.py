from pathlib import Path

from yumemi.data.tokenization.base import Tokenizer
from yumemi.data.tokenization.char import CharTokenizer
from yumemi.data.tokenization.hf import FILENAME, HFTokenizer


def load_saved(directory: Path) -> Tokenizer:
    if (directory / "char_vocab.json").exists():
        return CharTokenizer.load(directory)
    if (directory / FILENAME).exists():
        return HFTokenizer.load(directory, (directory / "eos_token.txt").read_text(encoding="utf-8"))
    raise FileNotFoundError(f"no saved tokenizer in {directory}")

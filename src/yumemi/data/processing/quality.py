from dataclasses import dataclass

from yumemi.data.processing.base import steps
from yumemi.data.processing.reasons import reject
from yumemi.data.records import Record

_BULLETS = ("•", "‣", "◦", "\N{HYPHEN BULLET}", "●", "▪", "-", "*", "\N{EN DASH}", "—")
_ELLIPSES = ("...", "…")


@steps.register("quality")
@dataclass(frozen=True, slots=True)
class QualityFilter:
    min_alpha_word_ratio: float = 0.8
    max_symbol_word_ratio: float = 0.1
    min_mean_word_len: float = 3.0
    max_mean_word_len: float = 10.0
    max_bullet_line_frac: float = 0.9
    max_ellipsis_line_frac: float = 0.3
    name = "quality"

    def __call__(self, record: Record) -> Record | None:
        text = record.text
        words = text.split()
        if not words:
            return reject(self.name, "no_words", record)
        alpha = sum(any(c.isalpha() for c in word) for word in words) / len(words)
        if alpha < self.min_alpha_word_ratio:
            return reject(self.name, "low_alpha", record, ratio=round(alpha, 3))
        symbols = (text.count("#") + sum(text.count(e) for e in _ELLIPSES)) / len(words)
        if symbols > self.max_symbol_word_ratio:
            return reject(self.name, "symbols", record, ratio=round(symbols, 3))
        mean = sum(map(len, words)) / len(words)
        if not self.min_mean_word_len <= mean <= self.max_mean_word_len:
            return reject(self.name, "word_length", record, mean=round(mean, 2))
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        bullets = sum(line.startswith(_BULLETS) for line in lines) / len(lines)
        if bullets > self.max_bullet_line_frac:
            return reject(self.name, "bullets", record, fraction=round(bullets, 3))
        ellipses = sum(line.endswith(_ELLIPSES) for line in lines) / len(lines)
        if ellipses > self.max_ellipsis_line_frac:
            return reject(self.name, "ellipsis", record, fraction=round(ellipses, 3))
        return record

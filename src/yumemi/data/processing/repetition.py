import re
from collections import Counter
from dataclasses import dataclass

from yumemi.data.processing.base import steps
from yumemi.data.processing.reasons import reject
from yumemi.data.records import Record

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def duplicate_fraction(items: list[str]) -> float:
    return 1 - len(set(items)) / len(items) if items else 0.0


def top_ngram_coverage(words: list[str], n: int) -> float:
    if len(words) < n:
        return 0.0
    gram, count = Counter(zip(*(words[i:] for i in range(n)), strict=False)).most_common(1)[0]
    if count < 2:
        return 0.0
    return count * sum(map(len, gram)) / sum(map(len, words))


@steps.register("repetition")
@dataclass(frozen=True, slots=True)
class RepetitionFilter:
    max_dup_line_frac: float = 0.30
    max_dup_para_frac: float = 0.30
    max_top_2gram_frac: float = 0.20
    max_top_3gram_frac: float = 0.18
    max_top_4gram_frac: float = 0.16
    name = "repetition"

    def __call__(self, record: Record) -> Record | None:
        text = record.text
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if (frac := duplicate_fraction(lines)) > self.max_dup_line_frac:
            return reject(self.name, "dup_lines", record, fraction=round(frac, 3))
        paragraphs = [p.strip() for p in _PARAGRAPH_BREAK.split(text) if p.strip()]
        if (frac := duplicate_fraction(paragraphs)) > self.max_dup_para_frac:
            return reject(self.name, "dup_paragraphs", record, fraction=round(frac, 3))
        words = text.split()
        limits = ((2, self.max_top_2gram_frac), (3, self.max_top_3gram_frac), (4, self.max_top_4gram_frac))
        for n, limit in limits:
            if (coverage := top_ngram_coverage(words, n)) > limit:
                return reject(self.name, f"top_{n}gram", record, coverage=round(coverage, 3))
        return record

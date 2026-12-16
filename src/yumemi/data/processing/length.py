from dataclasses import dataclass

from yumemi.data.processing.base import steps
from yumemi.data.processing.reasons import reject
from yumemi.data.records import Record


@steps.register("length")
@dataclass(frozen=True, slots=True)
class LengthFilter:
    min_chars: int = 1
    max_chars: int | None = None
    min_words: int = 0
    name = "length"

    def __call__(self, record: Record) -> Record | None:
        chars = len(record.text)
        if chars < self.min_chars:
            return reject(self.name, "too_short", record, chars=chars)
        if self.max_chars is not None and chars > self.max_chars:
            return reject(self.name, "too_long", record, chars=chars)
        words = len(record.text.split())
        if words < self.min_words:
            return reject(self.name, "too_few_words", record, words=words)
        return record

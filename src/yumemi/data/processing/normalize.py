import re
import unicodedata

from yumemi.data.processing.base import steps
from yumemi.data.processing.reasons import reject
from yumemi.data.records import Record

_LINE_ENDINGS = re.compile(r"\r\n?")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_BLANK_RUNS = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _LINE_ENDINGS.sub("\n", text)
    text = _CONTROL.sub("", text)
    return _BLANK_RUNS.sub("\n\n", text).strip()


@steps.register("normalize")
class Normalize:
    name = "normalize"

    def __call__(self, record: Record) -> Record | None:
        text = normalize_text(record.text)
        if not text:
            return reject(self.name, "empty", record)
        return record if text == record.text else record.with_text(text)

import re

from yumemi.data.processing.base import scoped, steps
from yumemi.data.records import Record
from yumemi.tracing import tracer

_URL = r"(?<![\w@.])(?:https?://|www\.)[^\s<>\"']*[^\s<>\"'.,;:!?)\]}]"
_EMAIL = r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}(?![\w-])"
_PL_PHONE = r"(?:(?:\+|00)48[ -]?|\(\+?48\)[ -]?)?(?:\d{3}[ -]?\d{3}[ -]?\d{3}|\d{2}[ -]\d{3}[ -]\d{2}[ -]\d{2})"
_INTL_PHONE = r"\+\d{1,3}(?:[ -]?\d){6,13}"
_PHONE = rf"(?<![\w+])(?:{_PL_PHONE}|{_INTL_PHONE})(?!\w)"
_NUMBER = r"(?<!\w)(?:[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?|\d(?:[ -]?\d){11,29})(?!\w)"

PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
    "urls": (re.compile(_URL), "<url>"),
    "emails": (re.compile(_EMAIL), "<email>"),
    "phones": (re.compile(_PHONE), "<phone>"),
    "numbers": (re.compile(_NUMBER), "<number>"),
}


@steps.register("pii_scrub")
class PiiScrub:
    name = "pii_scrub"

    def __init__(self, urls: bool = True, emails: bool = True, phones: bool = True, numbers: bool = True):
        enabled = {"urls": urls, "emails": emails, "phones": phones, "numbers": numbers}
        self._active = [(kind, *PATTERNS[kind]) for kind in PATTERNS if enabled[kind]]

    def __call__(self, record: Record) -> Record | None:
        text = record.text
        for kind, pattern, placeholder in self._active:
            text, replaced = pattern.subn(placeholder, text)
            if replaced:
                tracer().count(scoped(f"step.{self.name}.{kind}"), replaced)
        return record if text == record.text else record.with_text(text)

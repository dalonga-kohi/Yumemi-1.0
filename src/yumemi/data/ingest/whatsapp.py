import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from yumemi.data.ingest.base import ChatExport
from yumemi.data.ingest.model import Kind, RawChat, RawMessage
from yumemi.data.ingest.scan import FileScan
from yumemi.data.ingest.zone import Zone
from yumemi.data.sources.base import chat_sources

_MARKS = "‎‏"
_DATE = r"(?P<a>\d{1,4})(?P<sep>[./-])(?P<b>\d{1,2})[./-](?P<c>\d{1,4})"
_TIME = r"(?P<h>\d{1,2})[:.](?P<mi>\d{2})(?:[:.](?P<s>\d{2}))?(?:\s*(?P<ap>[ap]\.?\s?m\.?))?"
_HEADER = re.compile(rf"^[{_MARKS}]*(?P<open>\[)?{_DATE},?\s+{_TIME}(?(open)\]|\s*-)\s?(?P<rest>.*)$", re.IGNORECASE)
_NOTICE = re.compile(r"[‎‏]*(messages and calls are end-to-end encrypted|wiadomości i połączenia są szyfrowane)", re.I)
_SYSTEM_HEAD = re.compile(
    r"changed the subject from|changed this group|joined using this group|security code changed"
    r"|zmienił\(a\) temat grupy|zmienił\(a\) ikonę|dołączył\(a\) przy użyciu|kod bezpieczeństwa",
    re.IGNORECASE,
)
_EDITED = re.compile(
    rf"\s*[{_MARKS}]*<(this message was edited|ta wiadomość została edytowana)>\s*$", re.IGNORECASE
)
_DELETED = re.compile(
    r"this message was deleted|you deleted this message|ta wiadomość została usunięta|usunięto tę wiadomość"
    r"|usunąłeś tę wiadomość|usunęłaś tę wiadomość",
    re.IGNORECASE,
)
_ATTACHMENT = re.compile(r"<(attached|załączono): .*>|.+ \((file attached|plik załączony)\)", re.IGNORECASE)
_MEDIA = re.compile(
    r"<(media omitted|pominięto multimedia)>"
    r"|(image|video|audio|sticker|gif|document|contact card|video note|voice message)\s+omitted"
    r"|(obraz|film|dźwięk|naklejka|dokument|gif|karta kontaktowa|wiadomość głosowa|notatka wideo)\s+pominięt\w+",
    re.IGNORECASE,
)
_FILE_PREFIX = re.compile(r"^(whatsapp chat (with|-)|czat whatsapp (z|-)|czat z)\s+", re.IGNORECASE)


def chat_name(path: Path) -> str:
    stem = path.parent.name if path.stem == "_chat" else path.stem
    return _FILE_PREFIX.sub("", stem).strip() or stem


def _lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8-sig", errors="replace", newline=None) as handle:
        for line in handle:
            yield line.rstrip("\n")


def detect_order(path: Path) -> str:
    first_max = second_max = 0
    ampm = False
    separator = ""
    for line in _lines(path):
        match = _HEADER.match(line)
        if match is None:
            continue
        if len(match["a"]) == 4:
            return "ymd"
        first_max = max(first_max, int(match["a"]))
        second_max = max(second_max, int(match["b"]))
        ampm = ampm or bool(match["ap"])
        separator = separator or match["sep"]
    if first_max > 12:
        return "dmy"
    if second_max > 12 or (ampm and separator == "/"):
        return "mdy"
    return "dmy"


def _timestamp(match: re.Match[str], order: str, zone: Zone) -> datetime:
    a, b, c = int(match["a"]), int(match["b"]), int(match["c"])
    year, month, day = {"ymd": (a, b, c), "mdy": (c, a, b), "dmy": (c, b, a)}[order]
    year += 2000 if year < 100 else 0
    hour = int(match["h"])
    if match["ap"]:
        if not 1 <= hour <= 12:
            raise ValueError(f"hour {hour} with am/pm")
        hour = hour % 12 + (12 if match["ap"][0].lower() == "p" else 0)
    return zone.localize(datetime(year, month, day, hour, int(match["mi"]), int(match["s"] or 0)))


def _split_sender(first: str) -> tuple[str | None, str]:
    if _NOTICE.match(first):
        return None, first
    head, separator, body = first.partition(": ")
    if separator:
        return (None, first) if _SYSTEM_HEAD.search(head) else (head.strip(), body)
    if first.endswith(":"):
        return first[:-1].strip(), ""
    return None, first


def _classify(body: str) -> tuple[Kind, str]:
    head, _, rest = body.partition("\n")
    if _ATTACHMENT.fullmatch(head.strip()):
        return (Kind.TEXT, rest) if rest.strip() else (Kind.MEDIA, body)
    stripped = body.strip()
    if _DELETED.fullmatch(stripped):
        return Kind.SYSTEM, body
    if _MEDIA.fullmatch(stripped):
        return Kind.MEDIA, body
    return Kind.TEXT, body


def build_message(timestamp: datetime, lines: list[str]) -> RawMessage:
    first = lines[0].lstrip(_MARKS)
    author, first_body = _split_sender(first)
    if author is None:
        return RawMessage(timestamp, "system", "\n".join([first, *lines[1:]]), Kind.SYSTEM)
    body = _EDITED.sub("", "\n".join([first_body, *lines[1:]]).rstrip()).lstrip(_MARKS)
    kind, text = _classify(body)
    return RawMessage(timestamp, author, text, kind)


@chat_sources.register("whatsapp")
class WhatsAppExport(ChatExport):
    name = "whatsapp"
    patterns = ("*.txt",)

    def read_file(self, path: Path, scan: FileScan) -> Iterator[RawChat]:
        order = detect_order(path)
        messages: list[RawMessage] = []
        pending: tuple[datetime, list[str]] | None = None
        skipping = False
        for number, line in enumerate(_lines(path), 1):
            match = _HEADER.match(line)
            if match is None:
                if pending is not None:
                    pending[1].append(line)
                elif line.strip() and not skipping:
                    scan.bad_line(number, line)
                continue
            if pending is not None:
                messages.append(build_message(*pending))
            try:
                pending = (_timestamp(match, order, self.zone), [match["rest"]])
                skipping = False
            except ValueError:
                pending, skipping = None, True
                scan.bad_line(number, line)
        if pending is not None:
            messages.append(build_message(*pending))
        name = chat_name(path)
        yield RawChat(name, name, messages)

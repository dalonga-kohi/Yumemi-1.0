import re
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

_OFFSET = re.compile(r"(?:UTC|GMT)?(?P<sign>[+-])(?P<hours>\d{1,2})(?::?(?P<minutes>\d{2}))?", re.IGNORECASE)


def resolve_timezone(name: str) -> tzinfo:
    if name.upper() in {"UTC", "GMT", "Z"}:
        return UTC
    offset = _OFFSET.fullmatch(name.strip())
    if offset:
        delta = timedelta(hours=int(offset["hours"]), minutes=int(offset["minutes"] or 0))
        return timezone(-delta if offset["sign"] == "-" else delta)
    return ZoneInfo(name)


class Zone:
    def __init__(self, name: str | None = None):
        self._tz = resolve_timezone(name) if name else None

    def localize(self, naive: datetime) -> datetime:
        return naive.replace(tzinfo=self._tz) if self._tz else naive.astimezone()

    def convert(self, aware: datetime) -> datetime:
        return aware.astimezone(self._tz)

    def from_epoch(self, seconds: float) -> datetime:
        return self.convert(datetime.fromtimestamp(seconds, UTC))

import unicodedata
from collections.abc import Iterable


def normalize_name(name: str) -> str:
    return " ".join(unicodedata.normalize("NFC", name).split()).casefold()


class UserNames:
    def __init__(self, user: str | Iterable[str]):
        names = [user] if isinstance(user, str) else list(user)
        self._names = frozenset(normalize_name(name) for name in names if name.strip())
        if not self._names:
            raise ValueError("user must name at least one person")

    def matches(self, *names: str | None) -> bool:
        return any(name is not None and normalize_name(name) in self._names for name in names)

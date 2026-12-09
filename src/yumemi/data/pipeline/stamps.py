import hashlib
from pathlib import Path
from typing import Any

import orjson


def fingerprint(*parts: Any) -> str:
    payload = orjson.dumps(parts, option=orjson.OPT_SORT_KEYS, default=str)
    return hashlib.sha256(payload).hexdigest()[:16]


def _stamp_path(output: Path) -> Path:
    return output.with_name(output.name + ".stamp.json")


def _load(output: Path) -> dict[str, Any]:
    stamp = _stamp_path(output)
    return orjson.loads(stamp.read_bytes()) if stamp.exists() else {}


def is_fresh(output: Path, key: str) -> bool:
    return output.exists() and _load(output).get("key") == key


def mark(output: Path, key: str, stats: dict[str, Any] | None = None) -> None:
    payload = {"key": key, "stats": stats or {}}
    _stamp_path(output).write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2, default=str))


def read(output: Path) -> str:
    return _load(output).get("key", "")


def stats(output: Path) -> dict[str, Any]:
    return _load(output).get("stats", {})

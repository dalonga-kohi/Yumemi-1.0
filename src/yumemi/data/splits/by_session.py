from collections import Counter
from collections.abc import Iterable
from datetime import datetime

from yumemi.data.records import ChatMessage, Record
from yumemi.data.splits.base import splitters
from yumemi.tracing import tracer


def session_message(record: Record) -> ChatMessage:
    if not isinstance(record, ChatMessage) or not record.session_id:
        raise ValueError(f"by_session_date needs ChatMessage records with a session_id, "
                         f"got {type(record).__name__} {record.id!r}")
    return record


def holdout_size(count: int | None, fraction: float | None, total: int) -> int:
    if count is not None:
        return count
    fraction = 0.1 if fraction is None else fraction
    return max(1, round(total * fraction)) if fraction > 0 and total else 0


@splitters.register("by_session_date")
class SessionDateSplitter:
    def __init__(self, test_sessions: int | None = None, test_fraction: float | None = None,
                 val_sessions: int | None = None, val_fraction: float | None = None):
        self.test = (test_sessions, test_fraction)
        self.val = (val_sessions, val_fraction)
        for label, (count, fraction) in (("test", self.test), ("val", self.val)):
            if count is not None and fraction is not None:
                raise ValueError(f"by_session_date: set {label}_sessions or {label}_fraction, not both")
        self._splits: dict[str, str] | None = None

    def fit(self, records: Iterable[Record]) -> None:
        starts: dict[str, datetime] = {}
        for record in records:
            message = session_message(record)
            start = starts.get(message.session_id)
            if start is None or message.timestamp < start:
                starts[message.session_id] = message.timestamp
        ordered = sorted(starts, key=lambda s: (starts[s], s))
        n_test = holdout_size(*self.test, len(ordered))
        n_val = holdout_size(*self.val, len(ordered))
        n_train = max(0, len(ordered) - n_test - n_val)
        val_end = len(ordered) - n_test
        self._splits = {session: "train" if index < n_train else "val" if index < val_end else "test"
                        for index, session in enumerate(ordered)}
        counts = Counter(self._splits.values())
        for name in ("train", "val", "test"):
            tracer().gauge(f"split.by_session_date.{name}_sessions", counts[name])

    def assign(self, record: Record) -> str:
        if self._splits is None:
            raise RuntimeError("by_session_date: call fit() before assign()")
        session = session_message(record).session_id
        if session not in self._splits:
            raise KeyError(f"by_session_date: session {session!r} was not seen in fit()")
        return self._splits[session]

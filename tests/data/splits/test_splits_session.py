import random
from collections import defaultdict
from datetime import datetime, timedelta

import pytest

from yumemi.data.records import ChatMessage, Document, Role
from yumemi.data.splits import splitters

START = datetime(2026, 1, 1)


def message(session: str, day: int, minute: int) -> ChatMessage:
    return ChatMessage(id=f"{session}-{minute}", session_id=session, timestamp=START + timedelta(days=day,
                       minutes=minute), author="me", role=Role.USER, text="hi", source="test")


def conversation(sessions: int = 10, per_session: int = 5) -> list[ChatMessage]:
    records = [message(f"s{day}", day, minute) for day in range(sessions) for minute in range(per_session)]
    random.Random(0).shuffle(records)
    return records


def split_sessions(params: dict, records: list[ChatMessage]) -> dict[str, set[str]]:
    splitter = splitters.build({"kind": "by_session_date", "params": params})
    splitter.fit(records)
    by_session: dict[str, set[str]] = defaultdict(set)
    for record in records:
        by_session[record.session_id].add(splitter.assign(record))
    return by_session


def test_holds_out_latest_sessions_and_never_splits_a_session():
    by_session = split_sessions({"test_sessions": 2, "val_sessions": 3}, conversation())
    assert all(len(splits) == 1 for splits in by_session.values())
    assigned = {session: splits.pop() for session, splits in by_session.items()}
    assert {s for s, name in assigned.items() if name == "test"} == {"s8", "s9"}
    assert {s for s, name in assigned.items() if name == "val"} == {"s5", "s6", "s7"}
    assert sum(name == "train" for name in assigned.values()) == 5


def test_fractions_and_session_start_is_earliest_message():
    records = [*conversation(), message("late-start", 3, 60 * 24 * 20)]
    records.append(message("late-start", 0, -1))
    by_session = split_sessions({"test_fraction": 0.2, "val_fraction": 0.0}, records)
    assert by_session["late-start"] == {"train"}
    assert {s for s, splits in by_session.items() if splits == {"test"}} == {"s8", "s9"}
    assert not any(splits == {"val"} for splits in by_session.values())


def test_rejects_records_without_session():
    splitter = splitters.build({"kind": "by_session_date", "params": {"test_sessions": 1}})
    with pytest.raises(ValueError, match="session_id"):
        splitter.fit([Document(id="d", text="x", source="test")])
    with pytest.raises(ValueError, match="session_id"):
        splitter.fit([message("", 0, 0)])


def test_rejects_count_and_fraction_together_and_assign_before_fit():
    with pytest.raises(ValueError, match="not both"):
        splitters.build({"kind": "by_session_date", "params": {"test_sessions": 1, "test_fraction": 0.1}})
    with pytest.raises(RuntimeError, match="fit"):
        splitters.build({"kind": "by_session_date"}).assign(message("s0", 0, 0))

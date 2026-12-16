from collections.abc import Iterable
from typing import Protocol

from yumemi.data.records import Record
from yumemi.registry import Registry


class Splitter(Protocol):
    def fit(self, records: Iterable[Record]) -> None: ...

    def assign(self, record: Record) -> str: ...


splitters: Registry[Splitter] = Registry("splitters")

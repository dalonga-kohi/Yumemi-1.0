import logging
from enum import IntEnum


class Level(IntEnum):
    OFF = 0
    INFO = 1
    DEBUG = 2
    TRACE = 3

    @classmethod
    def parse(cls, value: "str | int | Level") -> "Level":
        if isinstance(value, Level):
            return value
        if isinstance(value, int):
            return cls(value)
        return cls[value.strip().upper()]

    def to_logging(self) -> int:
        return {
            Level.OFF: logging.CRITICAL + 1,
            Level.INFO: logging.INFO,
            Level.DEBUG: logging.DEBUG,
            Level.TRACE: 5,
        }[self]

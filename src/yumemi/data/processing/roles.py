from collections.abc import Sequence

from yumemi.data.processing.base import steps
from yumemi.data.processing.reasons import reject
from yumemi.data.records import ChatMessage, Record, Role


@steps.register("role_filter")
class RoleFilter:
    name = "role_filter"

    def __init__(self, roles: Sequence[str] = ("user",)):
        self.roles = frozenset(Role(role) for role in roles)

    def __call__(self, record: Record) -> Record | None:
        if isinstance(record, ChatMessage) and record.role not in self.roles:
            return reject(self.name, "role", record, role=record.role.value)
        return record

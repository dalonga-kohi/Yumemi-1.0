from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ComponentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    params: dict[str, Any] = Field(default_factory=dict)


class Registry[T]:
    def __init__(self, name: str):
        self.name = name
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, kind: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if kind in self._factories:
                raise ValueError(f"{self.name}: '{kind}' already registered")
            self._factories[kind] = factory
            return factory

        return decorator

    def build(self, spec: ComponentSpec | dict[str, Any]) -> T:
        spec = spec if isinstance(spec, ComponentSpec) else ComponentSpec.model_validate(spec)
        if spec.kind not in self._factories:
            raise KeyError(f"{self.name}: unknown kind '{spec.kind}', known: {self.kinds()}")
        return self._factories[spec.kind](**spec.params)

    def kinds(self) -> list[str]:
        return sorted(self._factories)

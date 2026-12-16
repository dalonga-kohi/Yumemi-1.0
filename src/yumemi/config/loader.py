from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


def apply_override(tree: dict[str, Any], assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"override must look like a.b.c=value, got {assignment!r}")
    dotted, raw = assignment.split("=", 1)
    keys = dotted.strip().split(".")
    node: Any = tree
    for key in keys[:-1]:
        node = node[int(key)] if isinstance(node, list) else node.setdefault(key, {})
    last = keys[-1]
    value = yaml.safe_load(raw)
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def load_tree(path: Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    tree = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for assignment in overrides:
        apply_override(tree, assignment)
    return tree


def load[M: BaseModel](model: type[M], path: Path, overrides: Sequence[str] = ()) -> M:
    return model.model_validate(load_tree(path, overrides))

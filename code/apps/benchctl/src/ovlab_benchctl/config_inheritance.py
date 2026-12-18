"""Shared inheritance for control, module and bundled configuration documents."""
from copy import deepcopy


def merge_config(parent: dict[str, object], child: dict[str, object]) -> dict[str, object]:
    result = deepcopy(parent)
    for key, value in child.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result

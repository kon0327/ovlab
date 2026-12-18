"""Shared validation for report declarations, canonical views and outputs."""
from collections.abc import Mapping
import math
from pathlib import PurePosixPath
import re
from types import MappingProxyType


class ReportModuleValidationError(ValueError):
    """A module-owned declaration, config or output inventory is invalid."""


class ReportModuleCompatibilityError(ValueError):
    """Selected canonical inputs cannot satisfy the report's declared contract."""


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ReportModuleValidationError(f"{name} must be a non-empty string")


def _identifier(value, name):
    _text(value, name)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is None:
        raise ReportModuleValidationError(f"{name} must be a portable identifier")


def _relative(value, name):
    _text(value, name)
    path = PurePosixPath(value)
    if (path.is_absolute() or ".." in path.parts or "\\" in value
            or ":" in value or any(ord(character) < 32 for character in value)
            or str(path) == "." or str(path) != value):
        raise ReportModuleValidationError(f"{name} must be a normalized relative POSIX path")
    return value


def _freeze(value, name="configuration"):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ReportModuleValidationError(f"{name} keys must be strings")
        return MappingProxyType({key: _freeze(item, name) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item, name) for item in value)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ReportModuleValidationError(f"{name} must contain finite JSON values")


def _strings(values, name, *, allowed=None, empty=False):
    if not isinstance(values, (list, tuple)):
        raise ReportModuleValidationError(f"{name} must be a sequence")
    values = tuple(values)
    for item in values:
        _text(item, name)
    if (not values and not empty) or len(set(values)) != len(values) or (allowed is not None and any(value not in allowed for value in values)):
        raise ReportModuleValidationError(f"{name} must contain unique supported values")
    return values

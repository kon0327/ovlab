"""Strict document primitives shared by the host and extension SDKs."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DocumentValidation:
    """Keep the caller's public exception type and path in every diagnostic."""

    error: type[Exception]

    def mapping(self, value: Any, path: str, *, required=(), optional=()) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise self.error(f"{path} must be a mapping")
        if not all(isinstance(key, str) for key in value):
            raise self.error(f"{path} must have string keys")
        required = set(required)
        missing = sorted(required.difference(value))
        if missing:
            raise self.error(f"{path} is missing required keys: {', '.join(missing)}")
        unknown = sorted(set(value).difference(required, optional))
        if unknown:
            raise self.error(f"{path} contains unknown keys: {', '.join(unknown)}")
        return value

    def exact_type(self, value: Any, expected: type | tuple[type, ...], path: str) -> None:
        types = expected if isinstance(expected, tuple) else (expected,)
        # bool is an int subclass. Match each scalar alternative independently.
        if not any(type(value) is kind if kind in (bool, int) else isinstance(value, kind) for kind in types):
            names = "/".join(item.__name__ for item in types)
            raise self.error(f"{path} must be {names}, got {type(value).__name__}")

    def enum(self, value: Any, choices: tuple[str, ...], path: str) -> None:
        self.exact_type(value, str, path)
        if value not in choices:
            raise self.error(f"{path} must be one of: {', '.join(choices)}")

    def non_empty_string(self, value: Any, path: str) -> None:
        self.exact_type(value, str, path)
        if not value.strip():
            raise self.error(f"{path} must not be empty")

    def number(self, value: Any, path: str) -> None:
        if type(value) not in (int, float):
            raise self.error(f"{path} must be a number")

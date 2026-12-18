"""Benchmark control and adapter exceptions."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ovlab_core.contracts import AdapterState


class BenchmarkAdapterError(Exception):
    """Base class for benchmark adapter errors."""


class BenchmarkLifecycleError(BenchmarkAdapterError):
    """Raised when an operation is invalid in the current adapter state."""

    def __init__(self, operation: str, state: AdapterState, reason: str | None = None) -> None:
        message = f"benchmark operation '{operation}' is invalid in state '{state.value}'"
        if reason:
            message = f"{message}: {reason}"
        super().__init__(message)
        self.operation = operation
        self.state = state


class BenchmarkStepError(BenchmarkAdapterError):
    """Raised when a benchmark cannot execute a valid step request."""


class BenchmarkPluginValidationError(ValueError):
    """A plugin-owned document violates its schema."""


class BenchmarkPluginCompatibilityError(ValueError):
    """Valid inputs cannot satisfy the benchmark's declared contract."""


class BenchmarkPluginReferenceError(ValueError):
    """A selected resource or implementation is unavailable."""


class BenchmarkPluginUnavailableError(RuntimeError):
    """The selected benchmark runtime cannot be started."""


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkPluginValidationError(f"{name} must be a non-empty string")

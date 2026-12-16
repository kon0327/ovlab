"""Standard-library-only control contracts for independent report providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from pathlib import PurePosixPath
import re
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import ReportOutput, ReportRequest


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


@dataclass(frozen=True, slots=True)
class ReportProfile:
    profile_id: str
    description: str

    def __post_init__(self):
        _identifier(self.profile_id, "profile_id")
        _text(self.description, "profile description")


@dataclass(frozen=True, slots=True)
class ReportMetricRequirement:
    metric_id: str
    method_versions: tuple[str, ...]
    unit: str
    scopes: tuple[str, ...] = ("episode",)
    required: bool = True

    def __post_init__(self):
        _identifier(self.metric_id, "metric_id")
        if not isinstance(self.unit, str):
            raise ReportModuleValidationError("metric unit must be a string")
        if type(self.required) is not bool:
            raise ReportModuleValidationError("required must be a boolean")
        object.__setattr__(self, "method_versions", _strings(self.method_versions, "method_versions"))
        object.__setattr__(self, "scopes", _strings(self.scopes, "scopes", allowed={"episode", "task", "run"}))


@dataclass(frozen=True, slots=True)
class AssetDefinition:
    path: str
    sha256: str

    def __post_init__(self):
        _relative(self.path, "asset path")
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ReportModuleValidationError("asset sha256 must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class ReportDefinition:
    report_id: str
    display_name: str
    description: str
    canonical_schemas: tuple[str, ...]
    run_categories: tuple[str, ...]
    profiles: tuple[ReportProfile, ...]
    metric_requirements: tuple[ReportMetricRequirement, ...] = ()
    assets: tuple[AssetDefinition, ...] = ()
    config_schema: Mapping = field(default_factory=dict)
    output_kinds: tuple[str, ...] = ("html",)

    def __post_init__(self):
        _identifier(self.report_id, "report_id")
        _text(self.display_name, "display_name")
        _text(self.description, "description")
        object.__setattr__(self, "canonical_schemas", _strings(self.canonical_schemas, "canonical_schemas"))
        object.__setattr__(self, "run_categories", _strings(self.run_categories, "run_categories", allowed={"evaluate", "train"}))
        object.__setattr__(self, "output_kinds", _strings(self.output_kinds, "output_kinds"))
        for kind in self.output_kinds:
            _identifier(kind, "output kind")
        for name, expected, identity in (
            ("profiles", ReportProfile, lambda item: item.profile_id),
            ("metric_requirements", ReportMetricRequirement, lambda item: item.metric_id),
            ("assets", AssetDefinition, lambda item: item.path),
        ):
            declared = getattr(self, name)
            if not isinstance(declared, (list, tuple)):
                raise ReportModuleValidationError(f"{name} must be a sequence")
            values = tuple(declared)
            if name == "profiles" and not values:
                raise ReportModuleValidationError("profiles must not be empty")
            if any(not isinstance(item, expected) for item in values):
                raise ReportModuleValidationError(f"{name} contains an invalid declaration")
            if len({identity(item) for item in values}) != len(values):
                raise ReportModuleValidationError(f"{name} contains duplicate declarations")
            object.__setattr__(self, name, values)
        if not isinstance(self.config_schema, Mapping):
            raise ReportModuleValidationError("config_schema must be a mapping")
        object.__setattr__(self, "config_schema", _freeze(self.config_schema, "config_schema"))


class ReportModule(ABC):
    """Read recorded results; render into core-owned staging; never select metrics.

    Control hooks must not import plotting/model/native implementations or acquire
    resources. Runtime hooks may import selected presentation dependencies. Core owns
    compatibility checks, read-only mounts, checksums and atomic publication.
    """

    api_version = "1"

    @abstractmethod
    def describe(self) -> ReportDefinition: ...

    @abstractmethod
    def normalize_config(self, document: Mapping, path: str) -> Mapping: ...

    def resolve_render_config(self, request: ReportRequest) -> Mapping:
        """Resolve runtime choices before cache lookup, without writing any files.

        The publisher records this configuration in the build identity and
        passes it to render. Providers without optional backends need no changes.
        """
        return request.config

    @abstractmethod
    def render(self, request: ReportRequest) -> ReportOutput: ...

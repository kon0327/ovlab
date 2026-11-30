"""Portable report selection, separate from scientific experiment identity."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
import math
from types import MappingProxyType

from .errors import ConfigSchemaError

REPORT_SELECTION_SCHEMA = "ovlab.report-selection/v1"


def plain(value):
    if is_dataclass(value):
        return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ConfigSchemaError("report controls must use string mapping keys")
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ConfigSchemaError("report controls must contain finite JSON values")


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class ReportSelection:
    provider: str
    profile: str
    settings: Mapping
    definition: Mapping
    selected_lock: Mapping

    def __post_init__(self):
        from .extensions import ProviderRef
        ref = ProviderRef.parse(self.provider)
        if ref.category != "module" or ref.kind != "report":
            raise ConfigSchemaError("report selection requires a module:report provider")
        if not isinstance(self.profile, str) or not self.profile:
            raise ConfigSchemaError("report selection requires an explicit supported profile")
        for name in ("settings", "definition", "selected_lock"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ConfigSchemaError(f"report selection {name} must be a mapping")
            object.__setattr__(self, name, _freeze(plain(value)))
        profiles = self.definition.get("profiles")
        if (not isinstance(profiles, tuple) or any(not isinstance(item, Mapping) for item in profiles)
                or self.profile not in {item.get("profile_id") for item in profiles}):
            raise ConfigSchemaError("report selection profile is absent from its declaration")
        providers = self.selected_lock.get("providers")
        if not isinstance(providers, Mapping) or set(providers) != {self.provider}:
            raise ConfigSchemaError("report selection requires an exact single-provider lock")

    def normalized_config_documents(self):
        return {self.provider: {"schema_version": "0.1.0", "kind": "report", "provider": self.provider,
                                "profile": self.profile, "settings": plain(self.settings)}}

    def _identity(self):
        return {"provider": self.provider, "profile": self.profile, "settings": plain(self.settings),
                "definition": plain(self.definition), "selected_lock": plain(self.selected_lock)}

    @property
    def module_hash(self):
        return hashlib.sha256(canonical(self._identity())).hexdigest()

    def document(self):
        return {"schema_version": REPORT_SELECTION_SCHEMA, **self._identity(), "module_hash": self.module_hash}

    @classmethod
    def from_document(cls, document):
        required = {"schema_version", "provider", "profile", "settings", "definition", "selected_lock", "module_hash"}
        if (not isinstance(document, Mapping) or set(document) != required
                or document.get("schema_version") != REPORT_SELECTION_SCHEMA):
            raise ConfigSchemaError("invalid report selection document")
        result = cls(*(document[name] for name in ("provider", "profile", "settings", "definition", "selected_lock")))
        if document["module_hash"] != result.module_hash:
            raise ConfigSchemaError("report selection identity differs from its controls")
        return result

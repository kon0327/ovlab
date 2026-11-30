"""Standard-library-only resolved metric controls and portable identities."""
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
import math
from types import MappingProxyType


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if value is None or type(value) in {str, int, bool} or type(value) is float and math.isfinite(value):
        return value
    raise ValueError("metric controls must contain finite JSON values")


@dataclass(frozen=True, slots=True)
class MetricSetSettings:
    enabled_metric_ids: tuple[str, ...]
    required_metric_ids: tuple[str, ...]
    configurations: Mapping[str, object]
    providers: Mapping[str, str]
    definitions: Mapping[str, object]
    selected_lock: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        enabled, required, configurations = tuple(self.enabled_metric_ids), tuple(self.required_metric_ids), dict(self.configurations)
        if not enabled or any(not isinstance(item, str) or not item for item in enabled) or len(enabled) != len(set(enabled)):
            raise ValueError("enabled_metric_ids must contain unique non-empty strings")
        if any(not isinstance(item, str) or not item for item in required) or len(required) != len(set(required)):
            raise ValueError("required_metric_ids must contain unique non-empty strings")
        if not set(required) <= set(enabled): raise ValueError("required metrics must be enabled")
        if set(configurations) != set(enabled): raise ValueError("every enabled metric must have one typed configuration")
        if set(self.providers) != set(enabled) or set(self.definitions) != set(enabled):
            raise ValueError("every enabled metric must have one explicit provider and definition")
        object.__setattr__(self, "enabled_metric_ids", enabled)
        object.__setattr__(self, "required_metric_ids", required)
        object.__setattr__(self, "configurations", _freeze(configurations))
        object.__setattr__(self, "providers", MappingProxyType(dict(self.providers)))
        object.__setattr__(self, "definitions", MappingProxyType(dict(self.definitions)))
        object.__setattr__(self, "selected_lock", _freeze(self.selected_lock))

    def bindings(self):
        def plain(value):
            if is_dataclass(value):
                return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
            if hasattr(value, "items"):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            return value
        return {metric_id: {"provider": self.providers[metric_id],
                            "settings": plain(self.configurations[metric_id]),
                            "definition": plain(self.definitions[metric_id])}
                for metric_id in self.enabled_metric_ids}

    def normalized_config_documents(self):
        return {binding["provider"]: {"schema_version": "0.1.0", "kind": "metric",
                "provider": binding["provider"], "settings": binding["settings"]}
                for binding in self.bindings().values()}

    @property
    def module_hash(self):
        def plain(value):
            if hasattr(value, "items"):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [plain(item) for item in value]
            return value
        payload = {"bindings": self.bindings(), "selected_lock": plain(self.selected_lock),
                   "required_metric_ids": list(self.required_metric_ids)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()



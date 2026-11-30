"""Generic finite canonical metric configuration and deterministic identity."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import math

from .errors import MetricValidationError


def canonical_config(config) -> dict:
    """Normalize provider-owned dataclasses or mappings without importing providers."""
    def normalize(value):
        if isinstance(value, Enum):
            return normalize(value.value)
        if is_dataclass(value) and not isinstance(value, type):
            return {item.name: normalize(getattr(value, item.name)) for item in fields(value)}
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise MetricValidationError("metric configuration keys must be strings")
            return {key: normalize(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        raise MetricValidationError("metric configurations must contain finite JSON values")

    normalized = normalize(config)
    if not isinstance(normalized, dict):
        raise MetricValidationError("metric configuration must be a dataclass or mapping")
    return normalized


def config_hash(config) -> str:
    encoded = json.dumps(canonical_config(config), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()

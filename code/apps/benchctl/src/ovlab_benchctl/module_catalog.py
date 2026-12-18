"""Control and configuration for selected modules."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .errors import ConfigCompatibilityError, ConfigError, ConfigReferenceError, ConfigSchemaError
from .extensions import MODULE_KINDS, ExtensionCatalog, ProviderRef
from .strict_yaml import load


def module_contract(kind):
    if kind == "metric":
        from ovlab_metric_sdk.plugin import MetricModule
        return MetricModule
    if kind == "report":
        from ovlab_report_sdk.plugin import ReportModule
        return ReportModule
    if kind == "quantization":
        from ovlab_policy_sdk.quantization_module import QuantizationModule
        return QuantizationModule
    raise ConfigCompatibilityError(f"unsupported module kind: {kind}")


def load_module(catalog, reference, *, expected_kind=None, acquire=False):
    ref = ProviderRef.parse(reference)
    if ref.category != "module":
        raise ConfigCompatibilityError(f"provider {ref} is not a module")
    if expected_kind is not None and ref.kind != expected_kind:
        raise ConfigCompatibilityError(f"provider {ref} has kind {ref.kind!r}, expected {expected_kind!r}")
    contract = module_contract(ref.kind)
    try:
        implementation = catalog.load_provider(str(ref), expected_kind=ref.kind,
                                               api_version=contract.api_version, contract=contract,
                                               acquire=acquire, strict_source=True)
        validate_module_definition(implementation, ref.kind, str(ref))
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigSchemaError(f"provider {ref} has invalid control metadata: {exc}") from exc
    return implementation


def validate_module_definition(implementation, kind, reference):
    if kind == "metric":
        from ovlab_metric_sdk.plugin import MetricDefinition
        definition_type = MetricDefinition
    elif kind == "quantization":
        from ovlab_policy_sdk.quantization_module import QuantizationDefinition
        definition_type = QuantizationDefinition
    else:
        from ovlab_report_sdk.plugin import ReportDefinition
        definition_type = ReportDefinition
    try:
        definition = implementation.describe()
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigCompatibilityError(f"provider {reference} has an invalid definition: {exc}") from exc
    if not isinstance(definition, definition_type):
        raise ConfigCompatibilityError(f"provider {reference} must describe a {definition_type.__name__}")
    return definition


def _plain(value):
    """Normalize immutable SDK mappings to deterministic finite JSON values."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ConfigSchemaError("module settings keys must be strings")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is not None and type(value) not in {str, int, float, bool}:
        raise ConfigSchemaError("module settings must contain JSON values")
    return value


def normalize_module_config(catalog, document, path="module configuration", *, expected_provider=None,
                            expected_kind=None, expected_project=None, acquire=False):
    """Check the neutral envelope and delegate settings to its selected owner."""
    if not isinstance(document, dict):
        raise ConfigSchemaError(f"{path} must be a mapping")
    kind = document.get("kind")
    allowed = {"schema_version", "kind", "id", "provider", "settings"}
    if kind == "report":
        allowed.add("profile")
    if set(document) - allowed:
        raise ConfigSchemaError(f"{path} contains unknown module configuration fields")
    if document.get("schema_version") != "0.1.0" or not isinstance(kind, str) or kind not in MODULE_KINDS:
        raise ConfigSchemaError(f"{path} requires schema_version '0.1.0' and a supported module kind")
    if expected_kind is not None and kind != expected_kind:
        raise ConfigCompatibilityError(f"{path} has kind {kind!r}, expected {expected_kind!r}")
    if "id" in document and (not isinstance(document["id"], str) or not document["id"].strip()):
        raise ConfigSchemaError(f"{path}.id must be a non-empty string")
    ref = ProviderRef.parse(document.get("provider"))
    if expected_project is not None and ref.project != expected_project:
        raise ConfigCompatibilityError(f"{path} must select a provider owned by {expected_project}")
    if expected_provider is not None and str(ref) != str(expected_provider):
        raise ConfigCompatibilityError(f"{path} must select provider {expected_provider}")
    implementation = load_module(catalog, str(ref), expected_kind=kind, acquire=acquire)
    settings = document.get("settings", {})
    if not isinstance(settings, dict):
        raise ConfigSchemaError(f"{path}.settings must be a mapping")
    try:
        normalized = implementation.normalize_config(deepcopy(settings), f"{path}.settings")
        if not isinstance(normalized, Mapping):
            raise ConfigSchemaError(f"{path}.settings normalization must return a mapping")
        result = {**document, "settings": _plain(normalized)}
        if kind == "report" and "profile" in document:
            profile = document["profile"]
            definition = implementation.describe()
            if not isinstance(profile, str) or profile not in {item.profile_id for item in definition.profiles}:
                raise ConfigCompatibilityError(f"{path}.profile is not supported by {ref}")
        json.dumps(result, allow_nan=False, sort_keys=True)
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigSchemaError(f"{path}: {exc}") from exc
    return result


def load_module_config(catalog: ExtensionCatalog, reference, *, expected_provider=None,
                       expected_kind=None, expected_project=None, acquire=False):
    """Resolve bounded inheritance, preserving the provider identity across extends.

    Module URI parents stay inside that project's config root; plain user
    references stay in configs/. Crossing owners requires an explicit URI.
    Only selected module owners are inspected, so unrelated remotes stay unused.
    """
    def source(value):
        if not isinstance(value, str) or not value:
            raise ConfigReferenceError("module configuration requires a non-empty reference")
        if value.startswith("module://"):
            path = catalog.config_path(value, acquire=acquire)
            owner = catalog.config_parts(value)[1]
            root = catalog.config_path(f"module://{owner}/.root-sentinel").parent
            return path, root
        candidate = Path(value)
        if candidate.is_absolute() or ":" in value or "\\" in value:
            raise ConfigReferenceError("user module configuration must be relative to configs/")
        relative = value.removeprefix("configs/")
        root = catalog.root / "configs"
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ConfigReferenceError("module configuration escapes configs/")
        return path, root.resolve()

    def read(path, owner_root, stack=()):
        if path in stack:
            raise ConfigSchemaError("module configuration extends cycle")
        if not path.is_file() or path.is_symlink():
            raise ConfigReferenceError(f"module configuration must be a regular file: {path}")
        document = load(path)
        parent = document.pop("extends", None)
        if parent is None:
            return document
        if not isinstance(parent, str) or not parent:
            raise ConfigSchemaError(f"{path}.extends must be a non-empty reference")
        if parent.startswith("module://"):
            parent_path, parent_root = source(parent)
        else:
            if Path(parent).is_absolute() or ":" in parent or "\\" in parent:
                raise ConfigReferenceError(f"{path}.extends must be relative or an explicit module URI")
            parent_path, parent_root = (path.parent / parent).resolve(), owner_root
            if not parent_path.is_relative_to(owner_root):
                raise ConfigReferenceError(f"{path}.extends escapes its configuration owner")
        base = read(parent_path, parent_root, (*stack, path))
        for field in ("kind", "provider"):
            if field in base and field in document and base[field] != document[field]:
                raise ConfigCompatibilityError(f"{path}.{field} must match its parent")
        from .config_inheritance import merge_config
        return merge_config(base, document)

    path, owner_root = source(reference)
    return normalize_module_config(catalog, read(path, owner_root), str(reference),
                                   expected_provider=expected_provider, expected_kind=expected_kind,
                                   expected_project=expected_project, acquire=acquire)


def module_config_identity(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()

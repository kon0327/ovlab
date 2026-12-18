"""Model-independent discovery of optional registered training extensions."""
from __future__ import annotations

import importlib
from contextlib import contextmanager
from collections.abc import Mapping

from ovlab_policy_sdk.training import CheckpointPreparationPlugin, TrainingPlugin

from .policy_plugins import registered_plugins
from ovlab_policy_sdk.training_errors import CheckpointBundleError, TrainingProfileError, TrainingRuntimeError


def _extensions(repository_root=None):
    seen = set()
    for owner in registered_plugins(repository_root):
        project = owner.descriptor.get("project")
        identities = owner.registry.get("source_identities")
        if project and identities is not None:
            source_id = owner.registry["projects"][project]["source_id"]
            if source_id not in identities:
                # An image/bundle registry can describe other installed model
                # choices, but only its frozen sources provide runtime hooks.
                continue
        declaration = owner.descriptor.get("training")
        if not isinstance(declaration, dict):
            continue
        key = (declaration.get("entrypoint"), tuple(declaration.get("implementations", ())))
        if key not in seen:
            seen.add(key)
            yield owner, declaration


def _load(owner, entrypoint, contract):
    candidates = owner.expose_sources()
    if not isinstance(entrypoint, str) or ":" not in entrypoint:
        raise TrainingRuntimeError("registered extension requires module:object entrypoint")
    module, symbol = entrypoint.split(":", 1)
    try:
        imported = importlib.import_module(module)
        owner.verify_loaded_module(imported, entrypoint, candidates=candidates)
        implementation = getattr(imported, symbol)
        if isinstance(implementation, type):
            implementation = implementation()
    except (ImportError, AttributeError, TypeError) as exc:
        raise TrainingRuntimeError(f"cannot load registered extension {entrypoint}: {exc}") from exc
    if not isinstance(implementation, contract) or implementation.api_version != "1":
        raise TrainingRuntimeError(f"registered extension {entrypoint} must implement {contract.__name__} API 1")
    return implementation


def training_registration(implementation, repository_root=None):
    matches = [(owner, declaration) for owner, declaration in _extensions(repository_root)
               if implementation in declaration.get("implementations", ())]
    if len(matches) != 1:
        raise TrainingProfileError(f"trainer implementation {implementation!r} must have exactly one registered provider")
    return matches[0]


def provider_for_profile(document, repository_root=None):
    trainer = document.get("trainer") if isinstance(document, Mapping) else None
    if not isinstance(trainer, Mapping) or not isinstance(trainer.get("implementation"), str):
        raise TrainingProfileError("training profile requires trainer.implementation")
    owner, declaration = training_registration(trainer["implementation"], repository_root)
    return _load(owner, declaration.get("entrypoint"), TrainingPlugin)


def provider_for_plan(plan, repository_root=None):
    scientific = plan.get("scientific", {})
    profile = scientific.get("profile")
    if isinstance(profile, Mapping) and isinstance(profile.get("trainer"), Mapping):
        return provider_for_profile(profile, repository_root)
    trainer = scientific.get("trainer", {})
    if isinstance(trainer, Mapping) and isinstance(trainer.get("id"), str):
        owner, declaration = training_registration(trainer["id"], repository_root)
        return _load(owner, declaration.get("entrypoint"), TrainingPlugin)
    raise CheckpointBundleError("training plan lacks a registered trainer identity")


def checkpoint_registration(checkpoint, repository_root=None):
    loader = checkpoint.get("expected_loader")
    matches = [(owner, declaration) for owner, declaration in _extensions(repository_root)
               if loader in declaration.get("expected_loaders", ())]
    if len(matches) != 1:
        raise CheckpointBundleError(f"checkpoint loader {loader!r} must have exactly one registered provider")
    return matches[0]


def provider_for_checkpoint(checkpoint, repository_root=None):
    owner, declaration = checkpoint_registration(checkpoint, repository_root)
    return _load(owner, declaration.get("entrypoint"), TrainingPlugin)


def preparation_provider(checkpoint, repository_root=None):
    owner, _ = checkpoint_registration(checkpoint, repository_root)
    declaration = owner.descriptor.get("preparation") or {}
    if checkpoint.get("expected_loader") not in declaration.get("expected_loaders", ()):
        raise CheckpointBundleError(f"plugin has no checkpoint preparation for loader {checkpoint.get('expected_loader')!r}")
    return _load(owner, declaration.get("entrypoint"), CheckpointPreparationPlugin), declaration


@contextmanager
def translate_provider_errors():
    from ovlab_policy_sdk.plugin import (
        PolicyPluginCompatibilityError, PolicyPluginReferenceError, PolicyPluginValidationError,
    )
    from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError

    try:
        yield
    except PolicyPluginCompatibilityError as exc:
        raise ConfigCompatibilityError(str(exc)) from exc
    except PolicyPluginReferenceError as exc:
        raise ConfigReferenceError(str(exc)) from exc
    except PolicyPluginValidationError as exc:
        raise ConfigSchemaError(str(exc)) from exc

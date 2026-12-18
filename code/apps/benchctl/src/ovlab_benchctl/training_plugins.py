"""Bind host services for planning, training and cross-stage checkpoint handoffs."""
from __future__ import annotations

from functools import wraps
from types import SimpleNamespace

from ovlab_policy_sdk.training_errors import TrainingProfileError
from ovlab_policy_sdk.training_services import training_host_scope

from . import training_providers as providers


def backend_for_profile(document, repository_root=None):
    return _BoundExtension(providers.provider_for_profile(document, repository_root))


def backend_for_plan(plan, repository_root=None):
    return _BoundExtension(providers.provider_for_plan(plan, repository_root))


def backend_for_checkpoint(checkpoint, repository_root=None):
    return _BoundExtension(providers.provider_for_checkpoint(checkpoint, repository_root))


def preparation_for_checkpoint(checkpoint, repository_root=None):
    implementation, declaration = providers.preparation_provider(checkpoint, repository_root)
    return _BoundExtension(implementation), declaration


def training_image(document, repository_root=None):
    implementation = document["trainer"]["implementation"]
    _, declaration = providers.training_registration(implementation, repository_root)
    image = declaration.get("images", {}).get(implementation)
    if not isinstance(image, dict) or any(not isinstance(image.get(key), str) for key in ("role", "image", "image_env")):
        raise TrainingProfileError(f"trainer {implementation!r} has no declared training image")
    return image


class _BoundExtension:
    """Supply SDK callbacks only while a registered extension hook executes."""
    def __init__(self, implementation):
        self.implementation = implementation

    def __getattr__(self, name):
        value = getattr(self.implementation, name)
        if not callable(value):
            return value
        @wraps(value)
        def call(*args, **kwargs):
            with training_host_scope(_host_services()), providers.translate_provider_errors():
                return value(*args, **kwargs)
        return call


def _host_services():
    from . import checkpointing
    from .schema import validate
    from .training_runs import TrainingRunStore, CheckpointBundleStore
    from .run_references import resolve_run_reference_tree
    def image_environment(repository_root, environment, env_file, variable):
        from .evaluation_preparation import environment_value
        return environment_value(environment, env_file, variable)
    return SimpleNamespace(
        checkpoint_spec=checkpointing.CheckpointSpec,
        checkpoint_spec_from_snapshot=checkpointing.checkpoint_spec_from_snapshot,
        default_global_cache=checkpointing.default_global_cache,
        resolve_finalized_training_checkpoint=checkpointing.resolve_finalized_training_checkpoint,
        verify_checkpoint=checkpointing.verify_checkpoint,
        local_checkpoint_override=checkpointing.local_checkpoint_override,
        training_store=TrainingRunStore, checkpoint_store=CheckpointBundleStore,
        resolve_run_reference=resolve_run_reference_tree, validate_document=validate,
        image_environment=image_environment,
    )


def finalizer_image(document, repository_root=None):
    implementation = document["trainer"]["implementation"]
    _, declaration = providers.training_registration(implementation, repository_root)
    image = declaration.get("finalizer")
    if not isinstance(image, dict) or any(not isinstance(image.get(key), str) for key in ("role", "image", "image_env")):
        raise TrainingProfileError(f"trainer {implementation!r} has no declared checkpoint finalizer image")
    return image

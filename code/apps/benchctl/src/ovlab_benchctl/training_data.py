"""Portable episode helpers and compatibility access to plugin data readers."""

from ovlab_policy_sdk.episodes import (
    PARTITION_ALGORITHM, PARTITION_SCHEMA, build_episode_manifest, validate_partition, verify_episode_manifest,
)


def __getattr__(name):
    from .training_plugins import extension_symbol
    return extension_symbol('training_data', name)

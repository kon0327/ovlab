"""Portable, provider-reported policy observations for rollout cost estimates.

PolicyCapabilities.metadata may contain rollout_evidence after model load.
Only device and gpu_model vary with placement. Providers keep per-worker
telemetry (timings, allocator counters) separately in rollout_observations.
Neither field is inferred from configuration or a scheduler allocation.
"""

from collections.abc import Mapping
import re


SCHEMA_VERSION = "ovlab.policy-evidence/v1"
IDENTITY_FIELDS = (
    "method_identity", "action_head_type", "checkpoint_id", "checkpoint_revision",
    "checkpoint_sha256", "checkpoint_aggregate_sha256",
)
_FIELDS = {"schema_version", "device", "gpu_model", *IDENTITY_FIELDS}


def validate_policy_evidence(value: Mapping) -> dict[str, str]:
    """Validate a present record strictly, including data loaded from a seal."""
    if not isinstance(value, Mapping) or value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"rollout_evidence must use {SCHEMA_VERSION}")
    if set(value) - _FIELDS:
        raise ValueError("unexpected rollout_evidence fields")
    for key, item in value.items():
        if not isinstance(item, str) or not item.isprintable() or not item or item.strip() != item:
            raise ValueError(f"invalid rollout_evidence.{key}")
        if key.endswith("_sha256") and not re.fullmatch(r"[a-f0-9]{64}", item):
            raise ValueError(f"invalid rollout_evidence.{key}")
    if not re.fullmatch(r"(?:cpu|cuda|mps|xpu|hpu|npu|hip|xla|tpu)(?::[0-9]+)?", value.get("device", "")):
        raise ValueError("invalid rollout_evidence.device")
    if value["device"].split(":")[0] == "cpu" and "gpu_model" in value:
        raise ValueError("CPU rollout_evidence cannot name a GPU")
    return dict(value)


def policy_evidence(*, device: str, gpu_model: str | None = None, **identity: str | None) -> dict[str, str]:
    """Build the capability record from the loaded policy's observations."""
    if set(identity) - set(IDENTITY_FIELDS):
        raise ValueError("unexpected rollout_evidence identity fields")
    values = {"schema_version": SCHEMA_VERSION, "device": device}
    if gpu_model is not None:
        values["gpu_model"] = gpu_model
    values.update((key, item) for key, item in identity.items() if item is not None)
    return validate_policy_evidence(values)


def common_policy_evidence(records):
    """Combine validated observations without inventing a worker placement."""
    identity = None
    devices, models = set(), set()
    for record in records:
        if record is None:
            devices.add(None)
            continue
        current = {key: record[key] for key in IDENTITY_FIELDS if key in record}
        if identity is not None and current != identity:
            raise ValueError("rollout_evidence policy identities disagree")
        identity = current
        devices.add(record["device"])
        models.add(record.get("gpu_model"))
    if not devices or None in devices:
        return None
    kinds = {device.split(":")[0] for device in devices}
    if len(kinds) != 1:
        return None
    return policy_evidence(
        device=next(iter(devices)) if len(devices) == 1 else next(iter(kinds)),
        gpu_model=next(iter(models)) if len(models) == 1 else None,
        **identity,
    )

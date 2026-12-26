"""Deterministic whole-episode selection and holdout checks for policy training."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import random
import re
from typing import Mapping

from .training_errors import TrainingProfileError, TrainingRuntimeError
from .training_identity import SHA256_RE, canonical_json, identity

PARTITION_SCHEMA = "ovlab.episode-partition/v1"
PARTITION_ALGORITHM = "stratified-episode-sha256/v1"
SEEDED_ID_ALGORITHM = "seeded-id-sha256/v1"


def sample_indices(length: int, count: int, *, seed: int) -> list[int]:
    """Select unique indexed frames in source order without touching global RNG."""
    if (type(length) is not int or type(count) is not int or not 1 <= count <= length
            or type(seed) is not int or seed < 0):
        raise ValueError("frame selection requires a nonnegative seed and 1 <= count <= length")
    return sorted(random.Random(seed).sample(range(length), count))


def validate_partition(value: object) -> dict:
    if not isinstance(value, dict):
        raise TrainingProfileError("dataset.partition must be a mapping")
    allowed = {"seed", "validation_fraction", "test_fraction", "groups", "max_episodes_per_group",
               "max_frames_per_episode", "frame_stride", "action_normalization", "algorithm",
               "group_by", "index_order", "action_normalization_dtype"}
    if set(value) - allowed:
        raise TrainingProfileError("dataset.partition contains unknown fields: " + ", ".join(sorted(set(value) - allowed)))
    if type(value.get("seed")) is not int or not 0 <= value["seed"] < 2**63:
        raise TrainingProfileError("dataset.partition.seed must be a nonnegative integer")
    for field, choices in (
        ("algorithm", (PARTITION_ALGORITHM, SEEDED_ID_ALGORITHM)),
        ("group_by", ("auto", "instruction")),
        ("index_order", ("source", "episode_id")),
        ("action_normalization_dtype", ("float64", "float32")),
    ):
        if field in value and value[field] not in choices:
            raise TrainingProfileError(f"dataset.partition.{field} must be one of {', '.join(choices)}")
    fraction = value.get("validation_fraction")
    if type(fraction) not in {int, float} or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise TrainingProfileError("dataset.partition.validation_fraction must be in (0, 1)")
    if "test_fraction" in value:
        test = value["test_fraction"]
        if type(test) not in {int, float} or not 0 < test < 1 or test + fraction >= 1:
            raise TrainingProfileError("dataset.partition.test_fraction must be positive and leave a training split")
    groups = value.get("groups")
    if groups is not None and (
        not isinstance(groups, list) or not groups or any(not isinstance(item, str) or not item.strip() for item in groups)
        or len(groups) != len(set(groups))
    ):
        raise TrainingProfileError("dataset.partition.groups must be unique nonempty exact group identifiers")
    for field in ("max_episodes_per_group", "max_frames_per_episode", "frame_stride"):
        item = value.get(field)
        if item is not None and (type(item) is not int or item < 1):
            raise TrainingProfileError(f"dataset.partition.{field} must be a positive integer or null")
    if value.get("action_normalization", "host") not in ("host", "train-q99"):
        raise TrainingProfileError("dataset.partition.action_normalization must be host or train-q99")
    normalized = dict(value)
    normalized["frame_stride"] = value.get("frame_stride") or 1
    normalized["action_normalization"] = value.get("action_normalization", "host")
    return json.loads(canonical_json(normalized))


def build_episode_manifest(records, partition: Mapping, *, source_identity: Mapping) -> dict:
    """Select and split whole episodes; input order and machine paths are irrelevant.

    Each record requires an immutable unique ``id``, ``group``, and positive
    ``frames`` count. Group labels are bridge metadata, never benchmark imports.
    """
    config = validate_partition(dict(partition))
    grouped = defaultdict(list)
    seen = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"].strip():
            raise TrainingRuntimeError("episode catalog requires nonempty immutable record IDs")
        if record["id"] in seen:
            raise TrainingRuntimeError("duplicate episode identity would risk split leakage")
        seen.add(record["id"])
        if not isinstance(record.get("group"), str) or not record["group"].strip() or type(record.get("frames")) is not int or record["frames"] < 1:
            raise TrainingRuntimeError("episode catalog requires a group and positive frame count")
        grouped[record["group"]].append(record)
    groups = config.get("groups") or sorted(grouped)
    absent = set(groups) - set(grouped)
    if absent:
        raise TrainingRuntimeError("requested episode groups are absent: " + ", ".join(sorted(absent)))
    if not groups:
        raise TrainingRuntimeError("episode source has no usable groups")
    seed = config["seed"]
    algorithm = config.get("algorithm", PARTITION_ALGORITHM)

    def rank(phase, group, row):
        # A seeded ID uses a single ordering for both the cap and the holdout.
        # Group membership still determines which episodes compete for each slot.
        key = (f"{seed}:{row['id']}" if algorithm == SEEDED_ID_ALGORITHM
               else f"{phase}:{seed}:{group}:{row['id']}")
        return hashlib.sha256(key.encode()).hexdigest(), row["id"]

    with_test = "test_fraction" in config
    splits = ("train", "validation", "test") if with_test else ("train", "validation")
    selected = []
    for group in sorted(groups):
        rows = sorted(grouped[group], key=lambda row: rank("select", group, row))
        limit = config.get("max_episodes_per_group")
        rows = rows if limit is None else rows[:limit]
        if len(rows) < 2:
            raise TrainingRuntimeError(f"episode group {group!r} needs at least two selected episodes for held-out validation")
        if with_test and len(rows) < 3:
            raise TrainingRuntimeError(f"episode group {group!r} needs at least three episodes for a separate test split")
        # Keep the existing validation order. Reserve at least one training
        # episode even when rounding the two fractions up in small groups.
        ordered = sorted(rows, key=lambda row: rank("split", group, row))
        validation_count = min(len(rows) - 1 - int(with_test), math.ceil(len(rows) * config["validation_fraction"]))
        held_out = {row["id"]: "validation" for row in ordered[:validation_count]}
        if with_test:
            stop = min(len(rows) - 1, validation_count + math.ceil(len(rows) * config["test_fraction"]))
            held_out.update({row["id"]: "test" for row in ordered[validation_count:stop]})
        for row in rows:
            frames = (row["frames"] + config.get("frame_stride", 1) - 1) // config.get("frame_stride", 1)
            if config.get("max_frames_per_episode") is not None:
                frames = min(frames, config["max_frames_per_episode"])
            selected.append({"id": row["id"], "group": group, "source_frames": row["frames"],
                             "frames": frames, "split": held_out.get(row["id"], "train")})
    document = {
        "schema_version": PARTITION_SCHEMA,
        "algorithm": algorithm,
        "source": dict(source_identity),
        "partition": config,
        "episodes": sorted(selected, key=lambda row: row["id"]),
        "counts": {split: {"episodes": sum(row["split"] == split for row in selected),
                           "frames": sum(row["frames"] for row in selected if row["split"] == split)}
                   for split in splits},
    }
    return dict(document, manifest_id=identity("episode-partition", document, 32))


def verify_episode_manifest(manifest: Mapping, *, expected_partition=None, expected_source=None) -> None:
    """Rebuild the selected split and optionally bind it to a caller's immutable plan."""
    if (not isinstance(manifest, Mapping) or manifest.get("schema_version") != PARTITION_SCHEMA
            or manifest.get("algorithm") not in (PARTITION_ALGORITHM, SEEDED_ID_ALGORITHM)):
        raise TrainingRuntimeError("unsupported episode partition manifest")
    expected = identity("episode-partition", {key: value for key, value in manifest.items() if key != "manifest_id"}, 32)
    if manifest.get("manifest_id") != expected:
        raise TrainingRuntimeError("episode partition manifest identity mismatch")
    try:
        # A recomputed document hash alone cannot tell whether an episode
        # has been moved from training to the declared holdout.
        records = [{"id": row["id"], "group": row["group"], "frames": row["source_frames"]}
                   for row in manifest["episodes"]]
        if expected_source is not None and any(
            key not in manifest["source"] or canonical_json(manifest["source"][key]) != canonical_json(value)
            for key, value in expected_source.items()
        ):
            raise TrainingRuntimeError("episode source differs from the scientific plan")
        config = manifest["partition"] if expected_partition is None else expected_partition
        expected = build_episode_manifest(records, config, source_identity=manifest["source"])
        if any(canonical_json(expected[key]) != canonical_json(manifest[key])
               for key in ("algorithm", "partition", "episodes", "counts")):
            raise TrainingRuntimeError("episode partition selection differs from its declared configuration")
    except (TypeError, KeyError, ValueError) as exc:
        raise TrainingRuntimeError("malformed episode partition") from exc


USAGE_SCHEMA = "ovlab.episode-usage/v1"


def episode_ids(manifest: Mapping, split: str) -> tuple[str, ...]:
    """Return episode identifiers in manifest order from a verified partition."""
    if split not in ("train", "validation", "test"):
        raise ValueError("unrecognized episode split")
    return tuple(row["id"] for row in manifest["episodes"] if row["split"] == split)


def _digest(value, name):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} requires a verified SHA-256 digest")
    return value


def _ids(values):
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError("expected episode IDs, not a string or mapping")
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError("expected an iterable of episode IDs") from exc
    if any(not isinstance(item, str) or not item.strip() for item in result):
        raise ValueError("expected nonempty episode IDs")
    return set(result)


def validate_usage(usage: Mapping) -> None:
    """Check persisted episode lists before using them as exclusion evidence."""
    inventories = ("training_episode_ids", "validation_episode_ids", "normalization_episode_ids")
    required = {"schema_version", "stage", "prepared_content_digest", "partition_manifest_id", *inventories}
    if (not isinstance(usage, Mapping) or not required <= usage.keys() <= required | {"raw_content_digest"}
            or usage["schema_version"] != USAGE_SCHEMA
            or not isinstance(usage["stage"], str) or not usage["stage"].strip()
            or not isinstance(usage["partition_manifest_id"], str)
            or not re.fullmatch("episode-partition-[0-9a-f]{32}", usage["partition_manifest_id"])):
        raise ValueError("invalid episode usage provenance")
    _digest(usage["prepared_content_digest"], "prepared data")
    if "raw_content_digest" in usage:
        _digest(usage["raw_content_digest"], "raw data")
    for field in inventories:
        items = usage[field]
        if not isinstance(items, list) or items != sorted(_ids(items)):
            raise ValueError(f"{field} requires a sorted list of unique episode IDs")
    train, validation, fitted = (set(usage[field]) for field in inventories)
    if not train or not validation or (train | fitted) & validation:
        raise ValueError("validation episodes must be separate from training and normalization fit")


def episode_usage(manifest: Mapping, *, stage: str, excluded_training_ids=()) -> dict:
    """Record whole-split use including selection and normalization fitting.

    Training exclusions operate after normalization. An excluded episode can
    therefore still have influenced the fitted statistics.
    """
    verify_episode_manifest(manifest)
    source = manifest["source"]
    train = episode_ids(manifest, "train")
    fitted = manifest["partition"]["action_normalization"] == "train-q99"
    if "normalization" in manifest:
        normalization = manifest["normalization"]
        if (not isinstance(normalization, Mapping) or normalization.get("fit_split") != ("train" if fitted else None)
                or normalization.get("source") != manifest["partition"]["action_normalization"]):
            raise ValueError("normalization fit differs from the partition")
    usage = {
        "schema_version": USAGE_SCHEMA, "stage": stage, "partition_manifest_id": manifest["manifest_id"],
        "prepared_content_digest": source.get("prepared_content_digest"),
        "training_episode_ids": sorted(set(train) - _ids(excluded_training_ids)),
        "validation_episode_ids": list(episode_ids(manifest, "validation")),
        "normalization_episode_ids": list(train) if fitted else [],
    }
    if source.get("raw_content_digest") is not None:
        usage["raw_content_digest"] = source["raw_content_digest"]
    validate_usage(usage)
    return usage


def validate_disjoint(episode_ids, excluded, *, role: str) -> None:
    """Reject any episode shared with an excluded role, irrespective of frame IDs."""
    overlap = _ids(episode_ids) & _ids(excluded)
    if overlap:
        raise ValueError(f"offline holdout overlaps {role} episodes ({len(overlap)})")


def same_episode_source(source: Mapping, *, prepared_content_digest: str, raw_content_digest=None) -> bool:
    """Match either raw or prepared content across partition and preprocessing changes."""
    prepared = _digest(prepared_content_digest, "holdout prepared data")
    other = _digest(source.get("prepared_content_digest"), "source prepared data")
    raw = None if raw_content_digest is None else _digest(raw_content_digest, "holdout raw data")
    other_raw = source.get("raw_content_digest")
    if other_raw is not None:
        _digest(other_raw, "source raw data")
    return prepared == other or (raw is not None and raw == other_raw)


def validate_holdout(episode_ids, *, split: str, prepared_content_digest: str, usage: Mapping,
                     raw_content_digest=None) -> None:
    """Allow validation for selection, but never report those episodes as test."""
    if split not in ("validation", "test"):
        raise ValueError("offline holdout requires a validation or test split")
    ids = _ids(episode_ids)
    if not ids:
        raise ValueError("offline holdout requires nonempty episode IDs")
    validate_usage(usage)
    if not same_episode_source(usage, prepared_content_digest=prepared_content_digest, raw_content_digest=raw_content_digest):
        return
    stage = usage["stage"].upper()
    validate_disjoint(ids, usage["training_episode_ids"], role=f"{stage} training")
    validate_disjoint(ids, usage["normalization_episode_ids"], role=f"{stage} normalization fit")
    if split == "test":
        validate_disjoint(ids, usage["validation_episode_ids"], role=f"{stage} validation")

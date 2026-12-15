"""Identity and pairing for offline evaluations across policy plugins."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

from .artifact_identity import SHA256_RE, canonical_json


@dataclass(frozen=True, slots=True)
class OfflineSample:
    episode_id: str
    sample_id: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.episode_id, self.sample_id)):
            raise ValueError("offline samples require nonempty episode and sample IDs")


@dataclass(frozen=True, slots=True)
class OfflineComparisonPlan:
    dataset_manifest_sha256: str
    split: str
    preprocessing_sha256: str
    output_schema: str
    samples: tuple[OfflineSample, ...]

    def __post_init__(self):
        for value in (self.dataset_manifest_sha256, self.preprocessing_sha256):
            if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
                raise ValueError("offline comparison requires dataset and preprocessing SHA-256 identities")
        if any(not isinstance(value, str) or not value.strip() for value in (self.split, self.output_schema)):
            raise ValueError("offline comparison requires a split and an output schema")
        samples = tuple(self.samples)
        if not samples or any(not isinstance(sample, OfflineSample) for sample in samples) or len(set(samples)) != len(samples):
            raise ValueError("offline comparison requires nonempty, unique planned samples")
        object.__setattr__(self, "samples", samples)

    @property
    def sha256(self) -> str:
        return sha256(canonical_json({
            "schema_version": "ovlab.offline-comparison/v1",
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "split": self.split,
            "preprocessing_sha256": self.preprocessing_sha256,
            "output_schema": self.output_schema,
            "samples": [(sample.episode_id, sample.sample_id) for sample in self.samples],
        })).hexdigest()


@dataclass(frozen=True, slots=True)
class OfflinePrediction:
    sample: OfflineSample
    output: object


@dataclass(frozen=True, slots=True)
class OfflinePredictions:
    plan_sha256: str
    policy_sha256: str
    predictions: Iterable[OfflinePrediction]
    resources: dict | None = None

    def __post_init__(self):
        if any(not isinstance(value, str) or not SHA256_RE.fullmatch(value)
               for value in (self.plan_sha256, self.policy_sha256)):
            raise ValueError("offline predictions require plan and policy SHA-256 identities")
        object.__setattr__(self, "predictions", tuple(self.predictions))
        if self.resources is not None:
            data = self.resources
            required = {"device", "sample_count", "elapsed_ns", "peak_allocated_bytes"}
            if (not isinstance(data, dict) or not required <= data.keys()
                    or not isinstance(data["device"], str) or not data["device"].strip()
                    or type(data["sample_count"]) is not int or data["sample_count"] != len(self.predictions)
                    or not self.predictions or type(data["elapsed_ns"]) is not int or data["elapsed_ns"] <= 0):
                raise ValueError("invalid offline timing or sample count")
            peak = data["peak_allocated_bytes"]
            if peak is not None and (type(peak) is not int or peak < 0):
                raise ValueError("invalid offline peak allocation")
            # Resource observations are evidence, never part of the pairing identity.
            import json

            object.__setattr__(self, "resources", json.loads(canonical_json(data)))


def pair_offline_predictions(
    plan: OfflineComparisonPlan, reference: OfflinePredictions, variant: OfflinePredictions,
) -> tuple[tuple[OfflineSample, object, object], ...]:
    """Align two complete outputs in plan order, leaving payloads to metric providers."""
    expected = frozenset(plan.samples)
    plan_sha256 = plan.sha256

    def ordered_inputs(evidence, role):
        if evidence.plan_sha256 != plan_sha256:
            raise ValueError(f"{role} predictions belong to a different offline comparison plan")
        indexed = {}
        for row in evidence.predictions:
            if not isinstance(row, OfflinePrediction) or not isinstance(row.sample, OfflineSample):
                raise ValueError(f"{role} predictions require typed sample records")
            if row.sample in indexed:
                raise ValueError(f"{role} predictions contain a duplicate sample")
            indexed[row.sample] = row.output
        if indexed.keys() != expected:
            raise ValueError(f"{role} predictions do not match the planned sample coverage")
        return indexed

    first = ordered_inputs(reference, "reference")
    second = ordered_inputs(variant, "variant")
    return tuple((sample, first[sample], second[sample]) for sample in plan.samples)

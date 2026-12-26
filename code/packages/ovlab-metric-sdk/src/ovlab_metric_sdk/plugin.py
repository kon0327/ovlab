"""Provider hooks for independent metric modules."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

from .definitions import (
    MetricDefinition, MetricDependency, MetricModuleCompatibilityError,
    MetricModuleValidationError, SignalRequirement, TraceFieldRequirement,
)

if TYPE_CHECKING:
    from .runtime import MetricRuntime


class MetricModule(ABC):
    """Stateless provider control hooks and an explicitly invoked runtime factory.

    ``describe`` and ``normalize_config`` may not acquire resources, initialize
    native/model runtimes, or import them. The orchestrator hashes the normalized
    finite JSON config. Explicit runtime hooks may import runtime dependencies.
    The API version is independent of the metric's scientific method version.
    """

    api_version = "1"

    @abstractmethod
    def describe(self) -> MetricDefinition: ...

    @abstractmethod
    def normalize_config(self, document: Mapping, path: str) -> Mapping: ...

    @abstractmethod
    def create_runtime(self, config: Mapping) -> MetricRuntime: ...


class PairedSuccessModule(MetricModule):
    """Optional cross-run capability with a caller-verified benchmark plan.

    Each input has ``run_id``, ``benchmark_plan_id`` and ``outcomes``. Every
    outcome has ``task_id``, ``rollout_index``, ``episode_seed``,
    ``initial_state_id`` and authoritative boolean ``success``. The caller
    supplies the intended pair roster independently of the observed outcomes.
    """

    supports_sample_size = False
    supports_noninferiority = False

    @abstractmethod
    def compare_paired_success(self, reference: Mapping, variant: Mapping, *, expected_pairs,
                               settings: Mapping) -> Mapping: ...

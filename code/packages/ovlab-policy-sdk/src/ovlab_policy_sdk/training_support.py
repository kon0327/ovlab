"""Public generic trainer lifecycle and artifact inspection helpers."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import os
from typing import Mapping

# Public SDK imports retained for training extensions.
from .checkpoint_tensors import (
    contiguous_payload_offset, inspect_safetensors, safetensors_fixed_sha256, safetensors_header,
)
from .quantization_module import QuantizationRuntime
from .training_identity import canonical_json
from .training_resume import TrainingRecovery

TRAINING_RUN_SCHEMA = "ovlab.training-run/v1"
TRAINING_RESULT_SCHEMA = "ovlab.training-result/v1"
CHECKPOINT_SCHEMA = "ovlab.checkpoint/v1"
CHECKPOINT_MANIFEST_SCHEMA = "ovlab.checkpoint-manifest/v1"
TRAINER_ADAPTER_VERSION = "1.0.0"

def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def append_jsonl(path: Path, document: Mapping):
    with path.open("ab") as stream:
        stream.write(canonical_json(document))
        stream.flush()
        os.fsync(stream.fileno())

@dataclass(slots=True)
class TrainingRunContext:
    run_id: str
    root: Path
    plan: Mapping[str, object]
    close_count: int = 0
    recovery: TrainingRecovery | None = None
    quantizer: QuantizationRuntime | None = None

    @property
    def staging_checkpoint(self) -> Path:
        return self.root / "staging-checkpoints" / "final"


class TrainerAdapter(ABC):
    """Generic owner-controlled training boundary."""

    @abstractmethod
    def capabilities(self) -> Mapping[str, object]: ...

    @abstractmethod
    def validate_profile(self, profile: Mapping[str, object]) -> None: ...

    @abstractmethod
    def resolve_plan(self, profile: Mapping[str, object], model: Mapping[str, object], dataset: Mapping[str, object]) -> Mapping[str, object]: ...

    @abstractmethod
    def preflight(self, plan: Mapping[str, object]) -> Mapping[str, object]: ...

    @abstractmethod
    def initialize(self, plan: Mapping[str, object], run_context: TrainingRunContext) -> None: ...

    @abstractmethod
    def train(self, plan: Mapping[str, object], run_context: TrainingRunContext) -> Mapping[str, object]: ...

    @abstractmethod
    def finalize(self, run_context: TrainingRunContext) -> Mapping[str, object]: ...

    @abstractmethod
    def interrupt(self, run_context: TrainingRunContext) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class ResumableTrainerAdapter(TrainerAdapter):
    """Optional recovery capability for trainers with explicit safe step boundaries."""

    @abstractmethod
    def recovery_identity(self, plan: Mapping[str, object]) -> Mapping[str, object]:
        """Return the state-format and runtime identities required for exact recovery."""

    @abstractmethod
    def restore_training_state(self, run_context: TrainingRunContext, path: Path, step: int) -> None:
        """Restore the opaque state after initialization and before continuing training."""

"""Model-independent control contract for PTQ and QAT providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class QuantizationDefinition:
    method: str
    mode: str
    format: str
    calibration: str

    def __post_init__(self):
        if self.mode not in {"ptq", "qat"}:
            raise ValueError("quantization mode must be ptq or qat")
        for field in ("method", "format", "calibration"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"quantization {field} must be a non-empty string")


class QuantizationModule(ABC):
    """Control hooks run on the host. create_quantizer runs inside the trainer."""

    api_version = "1"

    @abstractmethod
    def describe(self) -> QuantizationDefinition: ...

    @abstractmethod
    def normalize_config(self, settings: Mapping, path: str) -> Mapping: ...

    @abstractmethod
    def create_quantizer(self, settings: Mapping):
        """Return the runtime implementing the advertised format and calibration protocol."""

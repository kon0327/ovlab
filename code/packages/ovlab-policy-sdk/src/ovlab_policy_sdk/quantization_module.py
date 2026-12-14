"""Model-independent host declarations and worker protocols for quantization."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from inspect import Parameter, signature
from typing import Mapping, Protocol

from . import affine_int4, quantization


WEIGHT_PTQ_V1 = "ovlab.weight-ptq/v1"
MODEL_PTQ_V1 = "ovlab.model-ptq/v1"
FIXED_QAT_V1 = "ovlab.fixed-qat/v1"
AFFINE_QAT_V1 = "ovlab.affine-qat/v1"


class WeightPTQ(Protocol):
    """Return signed codes and BF16 scales for one dense linear weight."""

    def quantize(self, weight, layout, second_moment=None): ...


class ModelPTQ(Protocol):
    """Calibrate a working model with ordered forwards and a plugin's topology."""

    def calibrate(self, model, forward, samples, *, targets, block_of, skip_clip=(), log=print): ...
    def apply(self, model, tensors, record, *, targets): ...


class FixedQAT(Protocol):
    """Train FP32 masters with the initializer's symmetric group scales."""

    def master_from_codes(self, codes, scales, layout): ...
    def fake_quantize(self, master, scales, layout): ...
    def encode(self, master, scales, layout): ...


class AffineQAT(Protocol):
    """Keep affine zero points, scales and optional channel factors fixed."""

    def initialize(self, tensors, name, shape, *, method, layer, device): ...
    def fake_quantize(self, master, scales, zeros, channel_scale, *, dtype=None): ...
    def encode(self, master, scales, zeros, channel_scale, *, name): ...


QuantizationRuntime = WeightPTQ | ModelPTQ | FixedQAT | AffineQAT


_PROTOCOLS = {
    WEIGHT_PTQ_V1: ("ptq", quantization.FORMAT, WeightPTQ),
    MODEL_PTQ_V1: ("ptq", affine_int4.FORMAT, ModelPTQ),
    FIXED_QAT_V1: ("qat", quantization.FORMAT, FixedQAT),
    AFFINE_QAT_V1: ("qat", affine_int4.FORMAT, AffineQAT),
}


def validate_runtime(runtime, protocol: str) -> None:
    """Check the actual worker call forms without calling code on model weights."""
    if protocol not in _PROTOCOLS:
        raise ValueError(f"unsupported quantization protocol: {protocol!r}")
    interface = _PROTOCOLS[protocol][2]
    for name, stub in vars(interface).items():
        if name.startswith("_") or not callable(stub):
            continue
        method = getattr(runtime, name, None)
        if not callable(method) or getattr(method, "__func__", None) is stub:
            raise ValueError(f"{protocol} requires runtime method {name}")
        # A provider must accept calls both with and without the optional
        # arguments, including keyword-only topology and export arguments.
        parameters = list(signature(stub).parameters.values())[1:]
        try:
            actual = signature(method)
            for include_optional in (False, True):
                args, kwargs = [], {}
                for param in parameters:
                    if not include_optional and param.default is not Parameter.empty:
                        continue
                    if param.kind == Parameter.KEYWORD_ONLY:
                        kwargs[param.name] = None
                    else:
                        args.append(None)
                actual.bind(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{protocol} incompatible runtime method {name}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class LinearQuantizationSpec:
    """Resolved storage and execution semantics included in the scientific plan."""

    bits: int
    group_size: int | None
    packing: str
    scale_dtype: str
    ragged_groups: bool
    zero_point_dtype: str | None = None
    channel_scale_dtype: str | None = None
    master_dtype: str | None = None
    layer_type: str = "linear"
    group_axis: str = "input"
    load_format: str = "dequantized_bf16"


@dataclass(frozen=True, slots=True)
class QuantizationDefinition:
    method: str
    mode: str
    format: str
    calibration: str
    # Only archived v1 modules predate the runtime protocol field.
    protocol: str | None = None

    def __post_init__(self):
        if self.mode not in ("ptq", "qat"):
            raise ValueError("quantization mode must be ptq or qat")
        for field in ("method", "format", "calibration"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"quantization {field} must be a non-empty string")
        if self.protocol is not None:
            if (not isinstance(self.protocol, str) or self.protocol not in _PROTOCOLS
                    or _PROTOCOLS[self.protocol][:2] != (self.mode, self.format)):
                raise ValueError("quantization runtime protocol does not support this mode and format")

    def layout(self, settings: Mapping) -> LinearQuantizationSpec:
        """Resolve the normalized settings without importing a numerical runtime."""
        if self.protocol is None:
            raise ValueError("a versioned runtime protocol is required for new quantization plans")
        if "group_size" not in settings:
            raise ValueError("quantization settings must declare group_size")
        for key in ("format", "calibration"):
            if key in settings and settings[key] != getattr(self, key):
                raise ValueError(f"normalized {key} differs from the quantization definition")
        group = settings["group_size"]
        master = "F32" if self.mode == "qat" else None
        if self.format == quantization.FORMAT:
            bits = settings.get("bits")
            quantization.validate_group_settings(bits, group)
            return LinearQuantizationSpec(bits, group, "signed-lsb-first", "BF16", False, master_dtype=master)
        bits = settings.get("bits", affine_int4.BITS)
        affine_int4.validate_group_settings(bits, group)
        channels = "F32" if self.mode == "qat" or self.method == "awq" else None
        return LinearQuantizationSpec(bits, group, "unsigned-low-nibble-first-per-row", "F16", True,
                                      zero_point_dtype="U8", channel_scale_dtype=channels, master_dtype=master)

    def document(self, settings: Mapping) -> dict:
        return {**asdict(self), "layout": asdict(self.layout(settings))}


class QuantizationModule(ABC):
    """Control hooks run on the host. create_quantizer runs inside the trainer."""

    api_version = "1"

    @abstractmethod
    def describe(self) -> QuantizationDefinition: ...

    @abstractmethod
    def normalize_config(self, settings: Mapping, path: str) -> Mapping: ...

    @abstractmethod
    def create_quantizer(self, settings: Mapping) -> QuantizationRuntime:
        """Return the runtime implementing the advertised format and calibration protocol."""

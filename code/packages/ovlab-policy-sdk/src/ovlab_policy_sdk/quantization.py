"""Packed symmetric integer codes and portable linear-weight layout metadata."""

from array import array
from collections.abc import Mapping
from dataclasses import dataclass
import math
from operator import index


FORMAT = "symmetric-bf16-group/v1"
_SUPPORTED_BITS = {2, 3, 4, 6, 8}
_LAYOUT = "ovlab.quantized-linear/v1"


def _validate_bits(bits: int) -> None:
    if type(bits) is not int or bits not in _SUPPORTED_BITS:
        raise ValueError("quantization bits must be one of 2, 3, 4, 6, or 8")


def validate_group_settings(bits: int, group_size: int | None) -> None:
    """Validate symmetric storage settings before target dimensions are known."""
    _validate_bits(bits)
    if group_size is not None and (type(group_size) is not int or group_size < 1):
        raise ValueError("quantization group size must be null or a positive integer")


def _packed_size(count: int, bits: int) -> int:
    if type(count) is not int or count < 0:
        raise ValueError("quantized code count must be a nonnegative integer")
    return (count * bits + 7) // 8


def pack_codes(codes, *, bits: int, count: int) -> bytes:
    """Pack row-major symmetric codes in little-endian bit order.

    Codes use signed two's-complement. The most negative code is reserved so
    the positive and negative bounds match. Unused final bits are zero.
    """
    _validate_bits(bits)
    _packed_size(count, bits)
    result = bytearray()
    bound = (1 << (bits - 1)) - 1
    mask = (1 << bits) - 1
    pending = word = written = 0
    for raw_code in codes:
        if written == count:
            raise ValueError("quantized code count differs from the declared count")
        try:
            code = index(raw_code)
        except TypeError as exc:
            raise ValueError("quantized codes must be integers") from exc
        if isinstance(raw_code, bool) or not -bound <= code <= bound:
            raise ValueError(f"quantized code is outside the symmetric INT{bits} range")
        word |= (code & mask) << pending
        pending += bits
        if pending >= 8:
            result.append(word & 0xff)
            word >>= 8
            pending -= 8
        written += 1
    if written != count:
        raise ValueError("quantized code count differs from the declared count")
    if pending:
        result.append(word)
    return bytes(result)


def unpack_codes(payload: bytes, *, bits: int, count: int) -> array:
    """Decode symmetric codes into a compact signed byte array."""
    _validate_bits(bits)
    size = _packed_size(count, bits)
    if not isinstance(payload, bytes) or len(payload) != size:
        raise ValueError("packed payload length differs from the declared code count")
    last_bits = (count * bits) % 8
    if last_bits and payload[-1] >> last_bits:
        raise ValueError("packed payload contains nonzero padding bits")
    result = array("b")
    sign = 1 << (bits - 1)
    mask = (1 << bits) - 1
    pending = word = offset = 0
    for _ in range(count):
        if pending < bits:
            word |= payload[offset] << pending
            pending += 8
            offset += 1
        code = word & mask
        if code == sign:
            raise ValueError(f"packed payload uses the reserved symmetric INT{bits} code")
        result.append(code - (1 << bits) if code & sign else code)
        word >>= bits
        pending -= bits
    return result


@dataclass(frozen=True, slots=True)
class QuantizedLinearLayout:
    """Geometry and payload size for packed codes, BF16 scales and BF16 bias."""

    out_features: int
    in_features: int
    bits: int
    group_size: int | None = None
    has_bias: bool = False

    def __post_init__(self):
        validate_group_settings(self.bits, self.group_size)
        if any(type(n) is not int or n < 1 for n in (self.out_features, self.in_features)):
            raise ValueError("linear weight dimensions must be positive integers")
        if self.group_size is not None and self.in_features % self.group_size:
            raise ValueError("quantization group size must evenly divide input features")
        if type(self.has_bias) is not bool:
            raise ValueError("has_bias must be a boolean")

    def canonical(self) -> dict:
        return {
            "schema_version": _LAYOUT,
            "shape": [self.out_features, self.in_features],
            "bits": self.bits,
            "group_size": self.group_size,
            "has_bias": self.has_bias,
        }

    @classmethod
    def from_document(cls, document: Mapping):
        expected = {"schema_version", "shape", "bits", "group_size", "has_bias"}
        if not isinstance(document, Mapping) or set(document) != expected or document["schema_version"] != _LAYOUT:
            raise ValueError("unsupported quantized linear layout metadata")
        shape = document["shape"]
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError("quantized linear layout shape must have two dimensions")
        return cls(shape[0], shape[1], document["bits"], document["group_size"], document["has_bias"])

    @property
    def weight_count(self) -> int:
        return self.out_features * self.in_features

    @property
    def weight_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def group_width(self) -> int:
        return self.group_size or self.in_features

    @property
    def scale_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features // self.group_width)

    @property
    def bound(self) -> int:
        return (1 << (self.bits - 1)) - 1

    @property
    def scale_count(self) -> int:
        return math.prod(self.scale_shape)

    def tensor_inventory(self, prefix: str) -> dict[str, tuple[str, list[int]]]:
        """Safetensors names, dtypes and shapes for a single packed linear."""
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("a packed linear requires a nonempty tensor prefix")
        result = {
            f"{prefix}.codes": ("U8", [_packed_size(self.weight_count, self.bits)]),
            f"{prefix}.scales": ("BF16", list(self.scale_shape)),
        }
        if self.has_bias:
            result[f"{prefix}.bias"] = ("BF16", [self.out_features])
        return result

    def byte_accounting(self) -> dict:
        """Return payload bytes, independently of any container/file overhead."""
        codes = _packed_size(self.weight_count, self.bits)
        scales = 2 * self.scale_count
        bias = 2 * self.out_features if self.has_bias else 0
        payload = codes + scales + bias
        bf16 = 2 * self.weight_count + bias
        return {
            "code_bytes": codes,
            "scale_bytes": scales,
            "bias_bytes": bias,
            "payload_bytes": payload,
            "bf16_bytes": bf16,
            "ratio_to_bf16": payload / bf16,
            "bits_per_weight": 8 * payload / self.weight_count,
        }

    def pack(self, codes) -> bytes:
        return pack_codes(codes, bits=self.bits, count=self.weight_count)

    def unpack(self, payload: bytes) -> array:
        return unpack_codes(payload, bits=self.bits, count=self.weight_count)


def _float_weights(torch, weight, layout):
    shape = layout.weight_shape
    if (not isinstance(weight, torch.Tensor) or weight.layout != torch.strided
            or not weight.is_floating_point() or weight.shape != shape):
        raise ValueError("weight must be a dense floating tensor with the declared linear shape")
    value = weight.detach().to(torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError("linear weight contains non-finite values in FP32")
    return value


def _bf16_absmax_scales(torch, groups, bound):
    scales = (groups.abs().amax(dim=-1) / bound).to(torch.bfloat16)
    return torch.where(scales == 0, torch.ones_like(scales), scales)


def rtn_quantize(weight, layout: QuantizedLinearLayout):
    """Return INT8 codes and BF16 scales using symmetric round-to-nearest."""
    import torch

    weight = _float_weights(torch, weight, layout)
    groups = weight.reshape(*layout.scale_shape, layout.group_width)
    bound = layout.bound
    scales = _bf16_absmax_scales(torch, groups, bound)
    if not torch.isfinite(scales).all():
        raise ValueError("quantization scale is outside the BF16 range")
    codes = (groups / scales.float().unsqueeze(-1)).round().clamp(-bound, bound)
    return codes.reshape_as(weight).to(torch.int8), scales


def gptq_quantize(weight, second_moment, layout: QuantizedLinearLayout, *, block_size: int = 128,
                  damp_fraction: float = 0.01):
    """Block GPTQ from an input second moment, returning the same layout as RTN.

    Uses the original input column order. Each group scale is computed after
    propagating the errors from preceding columns through the inverse factor.
    """
    import torch

    if type(block_size) is not int or block_size < 1:
        raise ValueError("GPTQ block size must be a positive integer")
    if layout.group_size is not None and block_size % layout.group_size:
        raise ValueError("GPTQ block size must be a multiple of the group size")
    if type(damp_fraction) not in (int, float) or not math.isfinite(damp_fraction) or damp_fraction < 0:
        raise ValueError("GPTQ damping fraction must be finite and nonnegative")
    width = layout.in_features
    if (not isinstance(second_moment, torch.Tensor) or second_moment.layout != torch.strided
            or not second_moment.is_floating_point()
            or second_moment.shape != (width, width)):
        raise ValueError("GPTQ second moment must have one row and column per input feature")
    corrected = _float_weights(torch, weight, layout).clone()
    hessian = second_moment.detach().to(device=corrected.device, dtype=torch.float64).clone()
    if not torch.isfinite(hessian).all() or not torch.allclose(hessian, hessian.T, rtol=1e-10, atol=1e-12):
        raise ValueError("GPTQ second moment must be finite and symmetric")
    diagonal = hessian.diagonal()
    dead = diagonal == 0
    diagonal[dead] = 1
    corrected[:, dead] = 0
    diagonal.add_(damp_fraction * diagonal.mean())
    try:
        cholesky = torch.linalg.cholesky(hessian)
        inverse_factor = torch.linalg.cholesky(torch.cholesky_inverse(cholesky), upper=True).float()
    except torch.linalg.LinAlgError as exc:
        raise ValueError("GPTQ second moment is not positive definite after damping") from exc

    group_size = layout.group_width
    bound = layout.bound
    codes = torch.empty_like(corrected, dtype=torch.int8)
    scales = corrected.new_empty(layout.scale_shape)
    finite = torch.isfinite(inverse_factor).all()
    if layout.group_size is None:
        scales[:, 0] = _bf16_absmax_scales(torch, corrected, bound)
    for start in range(0, width, block_size):
        stop = min(start + block_size, width)
        columns = corrected[:, start:stop].clone()
        errors = torch.empty_like(columns)
        factor = inverse_factor[start:stop, start:stop]
        for offset in range(stop - start):
            column_index = start + offset
            group_index = column_index // group_size
            if layout.group_size is not None and column_index % group_size == 0:
                scales[:, group_index] = _bf16_absmax_scales(torch, columns[:, offset:offset + group_size], bound)
            scale = scales[:, group_index]
            column = columns[:, offset]
            code = (column / scale).round().clamp(-bound, bound)
            codes[:, column_index] = code.to(torch.int8)
            error = (column - code * scale) / factor[offset, offset]
            columns[:, offset:] -= error.unsqueeze(1) * factor[offset, offset:]
            errors[:, offset] = error
        finite &= torch.isfinite(errors).all()
        if stop < width:
            with torch.autocast(device_type=corrected.device.type, enabled=False):
                corrected[:, stop:] -= errors @ inverse_factor[start:stop, stop:]
    if not (finite & torch.isfinite(scales).all()):
        raise ValueError("GPTQ produced non-finite quantization values")
    return codes, scales.to(torch.bfloat16)


def validate_scales(scales, layout: QuantizedLinearLayout, device) -> None:
    """Validate the shared BF16 scale tensor used by PTQ and QAT."""
    import torch

    if (not isinstance(scales, torch.Tensor) or scales.layout != torch.strided or scales.dtype != torch.bfloat16
            or scales.shape != layout.scale_shape or scales.device != device):
        raise ValueError("quantization scales must be a dense BF16 tensor with the declared shape and device")
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("quantization scales must be finite and positive")


def dequantize_linear(codes, scales, layout: QuantizedLinearLayout, *, dtype=None):
    """Reconstruct dense weights from the row-major layout and BF16 scales."""
    import torch

    shape = layout.weight_shape
    if (not isinstance(codes, torch.Tensor) or codes.layout != torch.strided
            or codes.dtype != torch.int8 or codes.shape != shape):
        raise ValueError("quantized codes must be an INT8 tensor with the declared linear shape")
    validate_scales(scales, layout, codes.device)
    bound = layout.bound
    if (codes < -bound).any() or (codes > bound).any():
        raise ValueError("quantized codes are outside the declared symmetric range")
    dtype = torch.bfloat16 if dtype is None else dtype
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("dequantized weights require a floating dtype")
    groups = codes.reshape(*layout.scale_shape, layout.group_width).float()
    result = (groups * scales.float().unsqueeze(-1)).reshape(shape).to(dtype)
    if not torch.isfinite(result).all():
        raise ValueError("dequantized weights are outside the requested dtype range")
    return result

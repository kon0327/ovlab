"""Portable symmetric grouped weight payloads. Inspection needs no tensor runtime."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path
import struct

from .quantization import QuantizedLinearLayout, dequantize_linear


def tensor_sha256(tensor) -> str:
    """Hash canonical little-endian BF16 bytes, without layout metadata."""
    import torch

    if tensor.dtype != torch.bfloat16 or tensor.layout != torch.strided:
        raise ValueError("symmetric source tensors must be dense BF16")
    data = tensor.detach().cpu().contiguous().view(torch.int16).numpy().astype("<i2", copy=False)
    return hashlib.sha256(memoryview(data)).hexdigest()


def _validate_tensors(tensors, layout, prefix):
    import torch

    dtypes = {"U8": torch.uint8, "BF16": torch.bfloat16}
    expected = layout.tensor_inventory(prefix)
    if tensors.keys() != expected.keys():
        raise ValueError("packed tensor inventory differs from the declared linear layout")
    for name, (dtype, shape) in expected.items():
        value = tensors[name]
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.dtype != dtypes[dtype] or list(value.shape) != shape):
            raise ValueError(f"invalid packed tensor dtype or shape: {name}")
    if layout.has_bias and not torch.isfinite(tensors[f"{prefix}.bias"]).all():
        raise ValueError("packed bias must be finite")


def encode_layer(codes, scales, bias, layout: QuantizedLinearLayout, *, prefix: str):
    """Produce canonical CPU tensors and the exact dense BF16 reconstruction."""
    import torch

    codes, scales = codes.detach().cpu().contiguous(), scales.detach().cpu().contiguous()
    weight = dequantize_linear(codes, scales, layout)
    packed = layout.pack(memoryview(codes.flatten().numpy()))
    tensors = {f"{prefix}.codes": torch.frombuffer(bytearray(packed), dtype=torch.uint8),
               f"{prefix}.scales": scales}
    if bias is not None:
        tensors[f"{prefix}.bias"] = bias.detach().cpu().contiguous().clone()
    _validate_tensors(tensors, layout, prefix)
    return tensors, weight


def decode_layer(tensors: Mapping, layout: QuantizedLinearLayout, *, prefix: str):
    """Verify one layer and recover codes, scales, bias and dense BF16 weights."""
    import torch

    _validate_tensors(tensors, layout, prefix)
    packed = tensors[f"{prefix}.codes"].cpu().contiguous()
    codes = torch.frombuffer(layout.unpack(packed.numpy().tobytes()), dtype=torch.int8).reshape(layout.weight_shape)
    scales = tensors[f"{prefix}.scales"].cpu()
    bias = tensors[f"{prefix}.bias"].cpu() if layout.has_bias else None
    return codes, scales, bias, dequantize_linear(codes, scales, layout)


def _validate_packed(stream, layout):
    # Read a multiple of eight codes so that only the last block can have padding.
    # A reserved code has its sign bit set and all lower bits clear. Test these
    # bits in parallel, without unpacking a model-sized Python array.
    bits = layout.bits
    sign_pattern = sum(1 << (i * bits - 1) for i in range(1, 9)).to_bytes(bits, "little")
    remaining = layout.byte_accounting()["code_bytes"]
    while remaining:
        size = min(remaining, bits * 32768)
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("truncated packed codes")
        remaining -= size
        tail = (layout.weight_count * bits) % 8
        if not remaining and tail and raw[-1] >> tail:
            raise ValueError("packed payload contains nonzero padding bits")
        word = int.from_bytes(raw, "little")
        reserved = word & int.from_bytes(sign_pattern * ((size + bits - 1) // bits), "little")
        for shift in range(1, bits):
            reserved &= ~(word << shift)
        if reserved:
            raise ValueError(f"packed payload uses the reserved symmetric INT{bits} code")


def inspect_payload(path: Path, layouts: Mapping[str, QuantizedLinearLayout], *,
                    bias_sha256: Mapping[str, str] | None = None):
    """Check all tensor spans, dtypes, shapes and encoded values without Torch."""
    from .training_support import contiguous_payload_offset, inspect_safetensors

    tensors = inspect_safetensors(path)
    expected = {key: spec for prefix, layout in layouts.items()
                for key, spec in layout.tensor_inventory(prefix).items()}
    if {row["name"]: (row["dtype"], row["shape"]) for row in tensors} != expected:
        raise ValueError("packed tensor inventory differs from the manifest")
    if bias_sha256 is not None and bias_sha256.keys() != {p for p, spec in layouts.items() if spec.has_bias}:
        raise ValueError("source bias inventory differs from the manifest")
    offset = contiguous_payload_offset(path, tensors)
    with path.open("rb") as stream:
        for row in tensors:
            start, stop = row["byte_range"]
            prefix, kind = row["name"].rsplit(".", 1)
            stream.seek(offset + start)
            if kind == "codes":
                _validate_packed(stream, layouts[prefix])
            elif kind == "scales":
                # Positive finite BF16 values have unsigned bits 0x0001..0x7f7f.
                remaining = stop - start
                while remaining:
                    raw = stream.read(min(remaining, 1024 * 1024))
                    if not raw or any(not 0 < value < 0x7f80 for value, in struct.iter_unpack("<H", raw)):
                        raise ValueError("quantization scales must be finite and positive")
                    remaining -= len(raw)
            elif bias_sha256 is not None and hashlib.sha256(stream.read(stop - start)).hexdigest() != bias_sha256[prefix]:
                raise ValueError("source bias SHA-256 mismatch")
    return tensors


def fixed_weights_sha256(path: Path, layouts: Mapping[str, QuantizedLinearLayout]) -> str:
    """Commit to header, BF16 scales and biases, allowing only code updates."""
    from .training_support import safetensors_fixed_sha256

    return safetensors_fixed_sha256(path, mutable_names=[f"{prefix}.codes" for prefix in layouts])

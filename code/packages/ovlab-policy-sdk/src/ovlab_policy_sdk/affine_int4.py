"""Portable layout and codec for grouped affine INT4 weights."""
from dataclasses import dataclass
import hashlib
import math
import struct
import sys

from .checkpoint_tensors import contiguous_payload_offset, inspect_safetensors
from .training_identity import SHA256_RE, canonical_json

FORMAT = "int4-asym-group/v1"
BITS = 4
GROUP_SIZE = 128
METHODS = ("rtn", "gptq", "awq")
MERGED_IDENTITY = "ovlab.merged-linear/v1"


def validate_group_settings(bits: int, group_size: int) -> None:
    if type(bits) is not int or bits != BITS:
        raise ValueError("the affine INT4 format requires 4 bits")
    if type(group_size) is not int or group_size < 1:
        raise ValueError("invalid weight geometry for affine INT4 group size")


@dataclass(frozen=True, slots=True)
class AffineInt4Layout:
    """Row-padded INT4 codes, grouped affine parameters and optional AWQ factors."""

    out_features: int
    in_features: int
    group_size: int = GROUP_SIZE
    awq: bool = False

    def __post_init__(self):
        validate_group_settings(BITS, self.group_size)
        if any(type(n) is not int or n < 1 for n in (self.out_features, self.in_features)):
            raise ValueError("invalid weight geometry for affine INT4")
        if type(self.awq) is not bool:
            raise ValueError("affine INT4 channel scaling must be a boolean")

    @classmethod
    def from_layer(cls, layer, *, method, group_size, shape=None):
        """Unused and all-zero AWQ inputs use the RTN layout without channel factors."""
        if method not in METHODS or not isinstance(layer, dict):
            raise ValueError("invalid affine INT4 method or layer")
        dimensions = layer.get("shape", shape)
        if (not isinstance(dimensions, (tuple, list)) or len(dimensions) != 2
                or (shape is not None and tuple(shape) != tuple(dimensions))):
            raise ValueError("invalid weight geometry for affine INT4")
        if any(type(layer.get(key, False)) is not bool for key in ("unused", "all_inputs_zero")):
            raise ValueError("invalid affine INT4 fallback flags")
        awq = method == "awq" and not (layer.get("unused") or layer.get("all_inputs_zero"))
        return cls(*dimensions, group_size, awq)

    def _specs(self):
        rows, columns = self.out_features, self.in_features
        grouped = (rows, (columns + self.group_size - 1) // self.group_size)
        specs = {
            "qweight": ("U8", (rows, (columns + 1) // 2)),
            "scales": ("F16", grouped),
            "zeros": ("U8", grouped),
        }
        if self.awq:
            specs["awq_scale"] = ("F32", (columns,))
        return specs

    def tensor_specs(self, name):
        """Return full tensor names, safetensors dtypes and shapes without importing Torch."""
        if not isinstance(name, str) or not name:
            raise ValueError("affine INT4 requires a named layer")
        return {f"{name}.{key}": value for key, value in self._specs().items()}

    def byte_accounting(self):
        """Count stored payload bytes, excluding file headers and unchanged model biases."""
        sizes = {"U8": 1, "F16": 2, "F32": 4}
        counts = {key: sizes[dtype] * math.prod(shape) for key, (dtype, shape) in self._specs().items()}
        payload = sum(counts.values())
        weight_count = self.out_features * self.in_features
        return {"code_bytes": counts["qweight"], "scale_bytes": counts["scales"],
                "zero_bytes": counts["zeros"], "channel_scale_bytes": counts.get("awq_scale", 0),
                "payload_bytes": payload, "bf16_bytes": weight_count * 2,
                "ratio_to_bf16": payload / (2 * weight_count), "bits_per_weight": 8 * payload / weight_count}


def _layouts(record):
    if (not isinstance(record, dict) or record.get("format") != FORMAT or record.get("method") not in METHODS
            or type(record.get("bits")) is not int or record["bits"] != BITS
            or not isinstance(record.get("layers"), dict) or not record["layers"]):
        raise ValueError("invalid affine INT4 record")
    return {name: AffineInt4Layout.from_layer(layer, method=record["method"], group_size=record.get("group"))
            for name, layer in record["layers"].items()}


def validate_inventory(record, tensors):
    """Check all rows returned by inspect_safetensors against the portable record."""
    expected = {key: spec for name, layout in _layouts(record).items()
                for key, spec in layout.tensor_specs(name).items()}
    for row in tensors:
        if expected.pop(row["name"], None) != (row["dtype"], tuple(row["shape"])):
            raise ValueError(f"packed weights differ from their layer inventory: {row['name']}")
    if expected:
        raise ValueError(f"packed weights differ from their layer inventory: missing {next(iter(expected))}")


def inspect_payload(path, record):
    """Check the stored INT4 encoding without loading model weights or importing Torch."""
    tensors = inspect_safetensors(path)
    validate_inventory(record, tensors)
    offset = contiguous_payload_offset(path, tensors)
    with path.open("rb") as stream:
        for row in tensors:
            name, kind = row["name"].rsplit(".", 1)
            start, stop = row["byte_range"]
            if kind == "qweight" and record["layers"][name]["shape"][1] % 2 == 0:
                continue  # Both nibbles are data. Every possible byte is valid.
            stream.seek(offset + start)
            position = 0
            remaining = stop - start
            while remaining:
                raw = stream.read(min(remaining, 1024 * 1024))
                if not raw:
                    raise ValueError("truncated affine INT4 payload")
                if kind == "qweight":
                    stride = row["shape"][1]
                    if any(value > 15 for value in raw[(-1 - position) % stride::stride]):
                        raise ValueError(f"nonzero affine INT4 padding for {name}")
                elif kind == "zeros":
                    if max(raw) > 15:
                        raise ValueError(f"invalid affine zero point for {name}")
                else:
                    # Finiteness was checked by inspect_safetensors.
                    fmt = "<e" if kind == "scales" else "<f"
                    if any(value <= 0 for value, in struct.iter_unpack(fmt, raw)):
                        raise ValueError(f"nonpositive affine scale for {name}")
                remaining -= len(raw)
                position += len(raw)
    return tensors


def _tensor_digest(value):
    import torch

    tensor = value.detach().to("cpu").contiguous()
    digest = hashlib.sha256(canonical_json({"dtype": str(tensor.dtype), "shape": list(tensor.shape)}))
    data = tensor.view(torch.uint8).reshape(-1, tensor.element_size())
    if sys.byteorder != "little":
        data = data.flip(1)
    digest.update(memoryview(data.numpy()))
    return digest.hexdigest()


def merged_linear_identity(module):
    """Hash the merged weight and the FP32 output on the first basis vector.

    Evaluate W e_0 + b directly to avoid hardware-specific GEMM rounding and
    activation hooks. The probe includes bias, which the overlay never replaces.
    """
    weight = module.weight.detach()
    output = weight[:, 0].cpu().float()
    if module.bias is not None:
        output = output + module.bias.detach().cpu().float()
    return {"merged_weight_sha256": _tensor_digest(weight),
            "merged_probe_sha256": _tensor_digest(output)}


def validate_merged_identity(record):
    """Validate the entire fingerprint inventory without a model or Torch."""
    layers = record.get("layers")
    if not isinstance(layers, dict) or not layers or any(not isinstance(row, dict) for row in layers.values()):
        raise ValueError("invalid merged linear inventory")
    keys = ("merged_weight_sha256", "merged_probe_sha256")
    if "merged_identity" not in record:
        raise ValueError("missing merged linear identity version")
    if record["merged_identity"] != MERGED_IDENTITY:
        raise ValueError("unsupported merged linear identity")
    if any(not isinstance(row.get(key), str) or not SHA256_RE.fullmatch(row[key])
           for row in layers.values() for key in keys):
        raise ValueError("incomplete merged linear fingerprints")
    return MERGED_IDENTITY


def dequantize(codes, scales, zeros, group=GROUP_SIZE, awq_scale=None):
    """Float32 weight from integer codes; expands each group's scale and zero over its columns."""
    import torch

    columns = codes.shape[1]
    index = torch.arange(columns, device=codes.device) // group
    w = (codes.float() - zeros.float()[:, index]) * scales.float()[:, index]
    return w if awq_scale is None else w / awq_scale.float()[None, :]


def _nibbles(values):
    import torch

    encoded = values.to(torch.uint8)
    if not torch.equal(values, encoded) or (encoded > 15).any():
        raise ValueError("affine INT4 codes and zero points must be integers in [0, 15]")
    return encoded


def pack(codes):
    """Pack pairs into a byte, padding an odd final column with a zero high nibble."""
    import torch

    codes = _nibbles(codes)
    if codes.shape[1] % 2:
        codes = torch.cat([codes, codes.new_zeros(codes.shape[0], 1)], 1)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def unpack(packed, columns):
    import torch

    low, high = packed & 0x0F, packed >> 4
    return torch.stack([low, high], 2).reshape(packed.shape[0], -1)[:, :columns]


def _check_geometry(tensors, name, layout):
    import torch

    dtypes = {"U8": torch.uint8, "F16": torch.float16, "F32": torch.float32}
    if not layout.awq and f"{name}.awq_scale" in tensors:
        raise ValueError(f"unexpected awq_scale for asymmetric weight {name}")
    payload = {}
    for key, (dtype, dimensions) in layout.tensor_specs(name).items():
        kind = key.rsplit(".", 1)[1]
        value = tensors.get(key)
        if not isinstance(value, torch.Tensor) or value.dtype != dtypes[dtype] or value.shape != dimensions:
            raise ValueError(f"invalid {kind} for asymmetric weight {name}")
        payload[kind] = value
    return payload


def encode_layer(name, layout, codes, scales, zeros, channel_scale=None):
    """Convert PTQ or fixed QAT output to storage dtypes and contiguous CPU tensors."""
    import torch

    if tuple(codes.shape) != (layout.out_features, layout.in_features):
        raise ValueError(f"invalid code geometry for asymmetric weight {name}")
    payload = {
        f"{name}.qweight": pack(codes).cpu(),
        f"{name}.scales": scales.detach().half().cpu().contiguous(),
        f"{name}.zeros": _nibbles(zeros.detach()).cpu().contiguous(),
    }
    if channel_scale is not None:
        # Shared AWQ inputs require independent storage per layer for safetensors.
        payload[f"{name}.awq_scale"] = channel_scale.detach().float().cpu().contiguous().clone()
    decode_layer(payload, name, codes.shape, layout.group_size, awq=layout.awq)
    return payload


def decode_layer(tensors, name, shape, group, *, awq):
    """Validate packed geometry and return packed codes and affine parameters."""
    import torch

    rows, columns = shape
    payload = _check_geometry(tensors, name, AffineInt4Layout(rows, columns, group, awq))
    scales, zeros, packed = payload["scales"], payload["zeros"], payload["qweight"]
    channel_scale = payload.get("awq_scale")
    if (not torch.isfinite(scales).all() or (scales <= 0).any() or (zeros > 15).any()
            or (columns % 2 and (packed[:, -1] >> 4).any())
            or (channel_scale is not None and (not torch.isfinite(channel_scale).all() or (channel_scale <= 0).any()))):
        raise ValueError(f"invalid affine values for asymmetric weight {name}")
    return packed, scales, zeros, channel_scale


def verified_layers(model, tensors, record, *, targets, method, group):
    """Verify every target, bias and payload before allowing any weight replacement."""
    layouts = _layouts(record)
    if record["method"] != method or record["group"] != group:
        raise ValueError("asymmetric artifact differs from the selected format or settings")
    layers = record.get("layers", {})
    targets = tuple(targets)
    if not layers or len(layers) != len(targets) or set(layers) != set(targets):
        raise ValueError("asymmetric artifact does not cover the expected targets")
    expected_keys = set()
    decoded = {}
    dtypes = set()
    version = validate_merged_identity(record)
    for name in targets:
        layer = layers[name]
        module = model.get_submodule(name)
        weight = module.weight
        if any(layer.get(key) != value for key, value in merged_linear_identity(module).items()):
            raise ValueError(f"asymmetric artifact was calibrated on a different merged weight or bias: {name}")
        dtypes.add(weight.dtype)
        norm = float(weight.detach().float().norm())
        expected = layer.get("merged_weight_norm")
        if (list(weight.shape) != layer.get("shape") or type(expected) not in {float, int}
                or not math.isfinite(norm) or not math.isfinite(expected) or expected < 0
                or abs(norm - expected) > 1e-5 * expected):
            raise ValueError(f"asymmetric artifact was calibrated on a different merged weight: {name}")
        layout = layouts[name]
        expected_keys.update(layout.tensor_specs(name))
        decoded[name] = decode_layer(tensors, name, weight.shape, group, awq=layout.awq)
    if set(tensors) != expected_keys:
        raise ValueError("asymmetric artifact contains unexpected weight tensors")
    return decoded, dtypes, version


def apply(model, tensors, record, *, targets, method, group):
    """Apply a verified payload to a compatible merged base using dense weights."""
    import torch

    decoded, dtypes, version = verified_layers(model, tensors, record, targets=targets, method=method, group=group)
    for name, payload in decoded.items():
        weight = model.get_submodule(name).weight
        packed, scales, zeros, channel_scale = (None if item is None else item.to(weight.device) for item in payload)
        codes = unpack(packed, weight.shape[1])
        with torch.no_grad():
            weight.copy_(dequantize(codes, scales, zeros, group, channel_scale).to(weight.dtype))
    load_format = "dequantized_bf16" if dtypes == {torch.bfloat16} else "dequantized_dense"
    return {"format": FORMAT, "method": method, "layers": len(decoded), "load_format": load_format,
            "merged_identity": version}

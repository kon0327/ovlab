"""Portable decoder for the deployed grouped affine INT4 format."""
import hashlib
import math
import sys

from .training_identity import SHA256_RE, canonical_json

FORMAT = "int4-asym-group/v1"
METHODS = ("rtn", "gptq", "awq")
MERGED_IDENTITY = "ovlab.merged-linear/v1"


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


def validate_merged_identity(record, *, allow_legacy=True):
    """Validate the entire fingerprint inventory without a model or Torch."""
    layers = record.get("layers")
    if not isinstance(layers, dict) or not layers or any(not isinstance(row, dict) for row in layers.values()):
        raise ValueError("invalid merged linear inventory")
    keys = ("merged_weight_sha256", "merged_probe_sha256")
    if "merged_identity" not in record:
        if not allow_legacy or any(key in row for row in layers.values() for key in keys):
            raise ValueError("missing merged linear identity version")
        return "legacy-norm-only"
    if record["merged_identity"] != MERGED_IDENTITY:
        raise ValueError("unsupported merged linear identity")
    if any(not isinstance(row.get(key), str) or not SHA256_RE.fullmatch(row[key])
           for row in layers.values() for key in keys):
        raise ValueError("incomplete merged linear fingerprints")
    return MERGED_IDENTITY


def dequantize(codes, scales, zeros, group=128, awq_scale=None):
    """Float32 weight from integer codes; expands each group's scale and zero over its columns."""
    import torch

    columns = codes.shape[1]
    index = torch.arange(columns, device=codes.device) // group
    w = (codes.float() - zeros.float()[:, index]) * scales.float()[:, index]
    return w if awq_scale is None else w / awq_scale.float()[None, :]


def unpack(packed, columns):
    import torch

    low, high = packed & 0x0F, packed >> 4
    return torch.stack([low, high], 2).reshape(packed.shape[0], -1)[:, :columns]


def decode_layer(tensors, name, shape, group, *, awq):
    """Validate packed geometry and return packed codes and affine parameters."""
    import torch
    rows, columns = shape
    expected = {
        "qweight": (torch.uint8, (rows, (columns + 1) // 2)),
        "scales": (torch.float16, (rows, (columns + group - 1) // group)),
        "zeros": (torch.uint8, (rows, (columns + group - 1) // group)),
    }
    if awq:
        expected["awq_scale"] = (torch.float32, (columns,))
    payload = {}
    for kind, (dtype, dimensions) in expected.items():
        value = tensors.get(f"{name}.{kind}")
        if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.shape != dimensions:
            raise ValueError(f"invalid {kind} for asymmetric weight {name}")
        payload[kind] = value
    scales, zeros, packed = payload["scales"], payload["zeros"], payload["qweight"]
    channel_scale = payload.get("awq_scale")
    if (not torch.isfinite(scales).all() or (scales <= 0).any() or (zeros > 15).any()
            or (columns % 2 and (packed[:, -1] >> 4).any())
            or (channel_scale is not None and (not torch.isfinite(channel_scale).all() or (channel_scale <= 0).any()))):
        raise ValueError(f"invalid affine values for asymmetric weight {name}")
    return packed, scales, zeros, channel_scale


def _awq_layer(record, layer):
    return record["method"] == "awq" and not (layer.get("unused") or layer.get("all_inputs_zero"))


def apply(model, tensors, record, *, targets, method, group):
    """Apply a verified payload to a compatible merged base using dense weights."""
    import torch
    if (record.get("format") != FORMAT or record.get("method") != method
            or record.get("bits") != 4 or record.get("group") != group):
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
        if version == MERGED_IDENTITY:
            if any(layer.get(key) != value for key, value in merged_linear_identity(module).items()):
                raise ValueError(f"asymmetric artifact was calibrated on a different merged weight or bias: {name}")
        dtypes.add(weight.dtype)
        norm = float(weight.detach().float().norm())
        expected = layer.get("merged_weight_norm")
        if (list(weight.shape) != layer.get("shape") or type(expected) not in {float, int}
                or not math.isfinite(norm) or not math.isfinite(expected) or expected < 0
                or abs(norm - expected) > 1e-5 * expected):
            raise ValueError(f"asymmetric artifact was calibrated on a different merged weight: {name}")
        awq = _awq_layer(record, layer)
        expected_keys.update(f"{name}.{kind}" for kind in ("qweight", "scales", "zeros"))
        if awq:
            expected_keys.add(f"{name}.awq_scale")
        decoded[name] = decode_layer(tensors, name, weight.shape, group, awq=awq)
    if set(tensors) != expected_keys:
        raise ValueError("asymmetric artifact contains unexpected weight tensors")
    for name, payload in decoded.items():
        weight = model.get_submodule(name).weight
        packed, scales, zeros, channel_scale = (None if item is None else item.to(weight.device) for item in payload)
        codes = unpack(packed, weight.shape[1])
        with torch.no_grad():
            weight.copy_(dequantize(codes, scales, zeros, group, channel_scale).to(weight.dtype))
    load_format = "dequantized_bf16" if dtypes == {torch.bfloat16} else "dequantized_dense"
    return {"format": FORMAT, "method": method, "layers": len(layers), "load_format": load_format,
            "merged_identity": version}

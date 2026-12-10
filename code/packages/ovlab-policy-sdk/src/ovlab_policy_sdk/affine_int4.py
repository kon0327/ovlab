"""Portable decoder for the deployed grouped affine INT4 format."""
import math

FORMAT = "int4-asym-group/v1"
METHODS = ("rtn", "gptq", "awq")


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
    for name in targets:
        layer = layers[name]
        weight = model.get_submodule(name).weight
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
    return {"format": FORMAT, "method": method, "layers": len(layers), "load_format": load_format}

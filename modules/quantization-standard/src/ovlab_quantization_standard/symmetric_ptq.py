"""Symmetric RTN and GPTQ for providers using the packed linear weight format."""
import math

from ovlab_policy_sdk.quantization import QuantizedLinearLayout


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

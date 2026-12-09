"""Fixed-scale quantization-aware training using the packed linear weight layout."""

from functools import lru_cache

from .quantization import QuantizedLinearLayout, dequantize_linear


def fixed_scale_codes(master, scales, layout: QuantizedLinearLayout):
    """Round an FP32 master weight with fixed BF16 scales to symmetric INT8 codes."""
    import torch

    if not isinstance(layout, QuantizedLinearLayout):
        raise ValueError("fixed-scale quantization requires a QuantizedLinearLayout")
    shape = (layout.out_features, layout.in_features)
    if (not isinstance(master, torch.Tensor) or master.layout != torch.strided
            or master.dtype != torch.float32 or master.shape != shape):
        raise ValueError("master weight must be a dense FP32 tensor with the declared linear shape")
    group_size = layout.group_size or layout.in_features
    scale_shape = (layout.out_features, layout.in_features // group_size)
    if (not isinstance(scales, torch.Tensor) or scales.layout != torch.strided
            or scales.dtype != torch.bfloat16 or scales.shape != scale_shape or scales.device != master.device):
        raise ValueError("fixed scales must be a dense BF16 tensor with the declared shape and device")
    weight = master.detach()
    fixed_scales = scales.detach()
    if not torch.isfinite(weight).all():
        raise ValueError("master weight must contain only finite values")
    if not torch.isfinite(fixed_scales).all() or (fixed_scales <= 0).any():
        raise ValueError("fixed scales must be finite and positive")
    groups = weight.reshape(*scale_shape, group_size)
    bound = (1 << (layout.bits - 1)) - 1
    codes = (groups / fixed_scales.float().unsqueeze(-1)).round().clamp(-bound, bound)
    return codes.reshape(shape).to(torch.int8)


def master_from_codes(codes, scales, layout: QuantizedLinearLayout):
    """Recover the exact FP32 quantization lattice from an RTN or GPTQ artifact."""
    import torch

    with torch.no_grad():
        return dequantize_linear(codes, scales, layout, dtype=torch.float32)


@lru_cache(maxsize=1)
def _straight_through_op():
    import torch

    class StraightThrough(torch.autograd.Function):
        @staticmethod
        def forward(ctx, master, quantized):
            return quantized

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output.to(torch.float32), None

    return StraightThrough.apply


def fake_quantize_fixed(master, scales, layout: QuantizedLinearLayout):
    """Use the exact BF16 export in forward and pass gradients to the FP32 master."""
    codes = fixed_scale_codes(master, scales, layout)
    quantized = dequantize_linear(codes, scales.detach(), layout)
    return _straight_through_op()(master, quantized)

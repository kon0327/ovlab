"""Fixed-scale lattice training for asymmetric GPTQ and AWQ artifacts."""
import torch

from ovlab_policy_sdk.affine_int4 import AffineInt4Layout, decode_layer, dequantize, encode_layer, unpack

from .asymmetric import quantize_codes


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, quantized):
        return quantized

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.float(), None


class FixedAsymmetricQAT:
    def __init__(self, group_size):
        self.group_size = group_size

    def initialize(self, tensors, name, shape, *, method, layer, device):
        """Recover the FP32 lattice in the quantized domain, before AWQ unscaling."""
        if method not in {"gptq", "awq"}:
            raise ValueError("fixed asymmetric QAT requires a GPTQ or AWQ initializer")
        layout = AffineInt4Layout.from_layer(layer, method=method, group_size=self.group_size, shape=shape)
        parameters = decode_layer(tensors, name, shape, self.group_size, awq=layout.awq)
        packed, scales, zeros, channel_scale = (None if item is None else item.to(device) for item in parameters)
        codes = unpack(packed, shape[1])
        master = dequantize(codes, scales, zeros, self.group_size)
        return master, scales, zeros, channel_scale

    def _codes(self, master, scales, zeros):
        if master.dtype != torch.float32 or not torch.isfinite(master).all():
            raise ValueError("asymmetric QAT requires finite FP32 master weights")
        groups = torch.arange(master.shape[1], device=master.device) // self.group_size
        return quantize_codes(master.detach(), scales.float()[:, groups], zeros.float()[:, groups])

    def fake_quantize(self, master, scales, zeros, channel_scale, *, dtype=torch.bfloat16):
        codes = self._codes(master, scales, zeros)
        quantized = dequantize(codes, scales, zeros, self.group_size)
        weight = _StraightThrough.apply(master, quantized)
        if channel_scale is not None:
            weight = weight / channel_scale.float()[None, :]
        return weight.to(dtype)

    def encode(self, master, scales, zeros, channel_scale, *, name):
        layout = AffineInt4Layout(*master.shape, self.group_size, channel_scale is not None)
        return encode_layer(name, layout, self._codes(master, scales, zeros), scales, zeros, channel_scale)

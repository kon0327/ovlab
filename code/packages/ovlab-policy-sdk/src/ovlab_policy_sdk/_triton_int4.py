"""CUDA-only implementation for validated low-nibble-first affine INT4 payloads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode(codes, scale, zero, dense, count, cols, stride, groups, BLOCK: tl.constexpr):
    # Index the output so adjacent lanes write adjacent BF16 elements. Row padding
    # is in packed bytes only, even when the final input group is incomplete.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // cols
    col = idx % cols
    valid = idx < count
    byte = tl.load(codes + row * stride + col // 2, mask=valid, other=0).to(tl.int32)
    code = (byte >> ((col & 1) * 4)) & 15
    group = row * groups + col // 128
    s = tl.load(scale + group, mask=valid, other=0).to(tl.float32)
    z = tl.load(zero + group, mask=valid, other=0).to(tl.float32)
    value = (code.to(tl.float32) - z) * s
    tl.store(dense + idx, value.to(tl.bfloat16), mask=valid)


class PackedLinear(torch.nn.Module):
    """Keep only quantized buffers and the original bias between calls."""

    def __init__(self, source, codes, scales, zeros):
        super().__init__()
        self.in_features, self.out_features = source.in_features, source.out_features
        for name, value in (("codes", codes), ("scales", scales), ("zeros", zeros)):
            self.register_buffer(name, value.detach().to(source.weight.device).contiguous())
        self.register_buffer("bias", None if source.bias is None else source.bias.detach())
        self.eval()

    def dequantize(self):
        # A caller can rebind buffers after overlay validation. The kernel uses
        # dense row-major offsets and cannot infer storage bounds from pointers.
        rows, cols = self.out_features, self.in_features
        grouped = (rows, triton.cdiv(cols, 128))
        if (not self.codes.is_cuda or not 0 < rows * cols < 2**31
                or any(t.device != self.codes.device or not t.is_contiguous()
                       or t.dtype != dtype or t.shape != shape for t, dtype, shape in (
                           (self.codes, torch.uint8, (rows, triton.cdiv(cols, 2))),
                           (self.scales, torch.float16, grouped),
                           (self.zeros, torch.uint8, grouped),
                       ))):
            raise ValueError("invalid packed INT4 buffers")
        with torch.cuda.device(self.codes.device):
            out = torch.empty((self.out_features, self.in_features), dtype=torch.bfloat16, device=self.codes.device)
            _decode[(triton.cdiv(out.numel(), 2048),)](
                self.codes, self.scales, self.zeros, out, out.numel(), self.in_features,
                self.codes.shape[1], self.scales.shape[1], BLOCK=2048, num_warps=8)
            return out

    def forward(self, x):
        if self.training or x.dtype != torch.bfloat16 or x.device != self.codes.device:
            raise ValueError("packed INT4 requires evaluation and colocated BF16 inputs")
        return torch.nn.functional.linear(x, self.dequantize(), self.bias)

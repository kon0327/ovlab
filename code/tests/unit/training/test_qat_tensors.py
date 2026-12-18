import pytest

from ovlab_quantization_standard.symmetric_qat import fake_quantize_fixed, fixed_scale_codes, master_from_codes
from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear
from ovlab_quantization_standard.symmetric_ptq import gptq_quantize


torch = pytest.importorskip("torch")


def test_fixed_scale_rounds_ties_to_even_and_saturates():
    layout = QuantizedLinearLayout(1, 8, bits=3, group_size=4)
    master = torch.tensor([[-2.0, -0.75, -0.25, 0.75, 0.75, 1.25, 1.75, 20.0]])
    scales = torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16)
    codes = fixed_scale_codes(master, scales, layout)
    assert codes.dtype == torch.int8
    assert codes.tolist() == [[-3, -2, 0, 2, 2, 2, 3, 3]]


@pytest.mark.parametrize("bits,group_size", [(2, None), (3, 4), (8, 8)])
def test_fake_quantization_initializes_from_gptq_and_matches_packed_export(bits, group_size):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(4, 16, generator=generator, dtype=torch.float32)
    inputs = torch.randn(32, 16, generator=generator, dtype=torch.float64)
    layout = QuantizedLinearLayout(4, 16, bits=bits, group_size=group_size)
    codes, scales = gptq_quantize(weight, inputs.T @ inputs, layout, block_size=8)
    master = master_from_codes(codes, scales, layout).requires_grad_()
    assert torch.equal(fixed_scale_codes(master, scales, layout), codes)
    packed = layout.pack(codes.flatten().tolist())
    exported_codes = torch.tensor(layout.unpack(packed), dtype=torch.int8).reshape_as(codes)
    expected = dequantize_linear(exported_codes, scales, layout)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = fake_quantize_fixed(master, scales, layout)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_ste_passes_saturated_gradients_only_to_the_fp32_master():
    layout = QuantizedLinearLayout(2, 2, bits=2)
    master = torch.tensor([[8.0, -8.0], [1.5, 0.25]], requires_grad=True)
    scales = torch.tensor([[1.0], [0.5]], dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.tensor([[1.5, -0.25], [0.5, 2.5]], dtype=torch.bfloat16)
    weight = fake_quantize_fixed(master, scales, layout)
    weight.backward(upstream)
    assert master.grad.dtype == torch.float32
    assert torch.equal(master.grad, upstream.float())
    assert scales.grad is None


def test_fixed_scale_rejects_bad_geometry_dtype_and_nonfinite_values():
    layout = QuantizedLinearLayout(2, 4, bits=3, group_size=2)
    master = torch.ones(2, 4)
    scales = torch.ones(2, 2, dtype=torch.bfloat16)
    for bad_weight in (master[:, :3], master.bfloat16(), master.to_sparse()):
        with pytest.raises(ValueError, match="dense FP32"):
            fixed_scale_codes(bad_weight, scales, layout)
    for bad_scales in (scales[:, :1], scales.float(), scales.to_sparse()):
        with pytest.raises(ValueError, match="dense BF16"):
            fake_quantize_fixed(master, bad_scales, layout)
    for bad_scales in (scales * 0, -scales, scales * torch.inf, scales * torch.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            fixed_scale_codes(master, bad_scales, layout)
    with pytest.raises(ValueError, match="finite values"):
        fixed_scale_codes(master * torch.nan, scales, layout)

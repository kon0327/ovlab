import pytest

from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear
from ovlab_quantization_standard.symmetric_ptq import gptq_quantize, rtn_quantize


torch = pytest.importorskip("torch")


@pytest.mark.parametrize("bits,group_size", [(2, 8), (3, 4), (4, 8), (6, 8), (8, None)])
def test_gptq_with_identity_second_moment_matches_rtn_and_round_trips(bits, group_size):
    layout = QuantizedLinearLayout(12, 16, bits=bits, group_size=group_size)
    weight = torch.randn(12, 16, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    rtn_codes, rtn_scales = rtn_quantize(weight, layout)
    codes, scales = gptq_quantize(weight, torch.eye(16, dtype=torch.float64), layout, block_size=8)
    assert torch.equal(codes, rtn_codes)
    assert torch.equal(scales, rtn_scales)
    packed = layout.pack(codes.flatten().tolist())
    restored = torch.tensor(layout.unpack(packed), dtype=torch.int8).reshape_as(codes)
    assert torch.equal(dequantize_linear(restored, scales, layout), dequantize_linear(codes, scales, layout))


def test_gptq_improves_error_on_correlated_holdout():
    generator = torch.Generator().manual_seed(1)
    width = 32
    weight = torch.randn(24, width, generator=generator)
    mixing = torch.eye(width) + torch.randn(width, width, generator=generator) / width ** 0.5

    def moment():
        samples = torch.randn(512, width, generator=generator) @ mixing * torch.linspace(0.2, 3.0, width)
        return samples.T.double() @ samples.double() / samples.shape[0]

    layout = QuantizedLinearLayout(24, width, bits=4, group_size=8)
    calibration, holdout = moment(), moment()
    rtn_codes, rtn_scales = rtn_quantize(weight, layout)
    gptq_codes, gptq_scales = gptq_quantize(weight, calibration, layout, block_size=16)

    def output_error(codes, scales):
        delta = (dequantize_linear(codes, scales, layout, dtype=torch.float32) - weight).double()
        return ((delta @ holdout) * delta).sum()

    assert output_error(gptq_codes, gptq_scales) < output_error(rtn_codes, rtn_scales)


def test_tensor_quantization_rejects_mismatched_metadata_and_invalid_numbers():
    layout = QuantizedLinearLayout(2, 4, bits=3, group_size=2)
    weight = torch.tensor([[0.0, 0.0, 1.0, -0.5], [0.25, 0.5, 1.0, 0.25]])
    codes, scales = rtn_quantize(weight, layout)
    assert scales[0, 0] == 1
    assert dequantize_linear(codes, scales, layout).dtype == torch.bfloat16
    with pytest.raises(ValueError, match="group size"):
        gptq_quantize(weight, torch.eye(4), layout, block_size=3)
    with pytest.raises(ValueError, match="positive definite"):
        gptq_quantize(weight, -torch.eye(4), layout)
    with pytest.raises(ValueError, match="finite and symmetric"):
        gptq_quantize(weight, torch.ones(4, 4).triu(), layout)
    with pytest.raises(ValueError, match="non-finite"):
        rtn_quantize(weight * torch.inf, layout)
    with pytest.raises(ValueError, match="dense floating tensor"):
        rtn_quantize(weight.to_sparse(), layout)
    with pytest.raises(ValueError, match="declared symmetric range"):
        dequantize_linear(torch.full_like(codes, -4), scales, layout)
    with pytest.raises(ValueError, match="finite and positive"):
        dequantize_linear(codes, torch.zeros_like(scales), layout)


def test_gptq_preserves_fp32_block_updates_inside_autocast():
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(24, 64, generator=generator)
    calibration = torch.randn(128, 64, generator=generator).double()
    second_moment = calibration.T @ calibration
    layout = QuantizedLinearLayout(24, 64, bits=3, group_size=8)
    expected = gptq_quantize(weight, second_moment, layout, block_size=16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = gptq_quantize(weight, second_moment, layout, block_size=16)
    assert all(torch.equal(first, second) for first, second in zip(expected, actual))

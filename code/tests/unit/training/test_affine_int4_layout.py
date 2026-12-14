"""One portable affine inventory for host validation, calibration, reload and QAT."""
import subprocess
import sys

import pytest

from ovlab_policy_sdk.affine_int4 import (
    AffineInt4Layout, FORMAT, apply, decode_layer, encode_layer, unpack, validate_inventory,
)
from ovlab_policy_sdk.training_support import inspect_safetensors


def test_affine_inventory_inspection_is_dependency_light():
    subprocess.run([sys.executable, "-c", """
import sys
from ovlab_policy_sdk.affine_int4 import AffineInt4Layout, validate_inventory
layout = AffineInt4Layout(2, 129, 128, True)
assert layout.tensor_specs("decoder")["decoder.qweight"] == ("U8", (2, 65))
assert not {"torch", "tensorflow", "numpy", "safetensors"}.intersection(sys.modules)
"""], check=True)


def test_ragged_rows_and_group_bytes_are_accounted_separately():
    layout = AffineInt4Layout(2, 129, 128, True)
    assert layout.tensor_specs("block.proj") == {
        "block.proj.qweight": ("U8", (2, 65)), "block.proj.zeros": ("U8", (2, 2)),
        "block.proj.scales": ("F16", (2, 2)), "block.proj.awq_scale": ("F32", (129,)),
    }
    sizes = layout.byte_accounting()
    assert sizes["payload_bytes"] == 2 * 65 + 4 + 8 + 4 * 129
    assert sizes["bits_per_weight"] == 8 * sizes["payload_bytes"] / 258
    assert AffineInt4Layout(2, 129).byte_accounting()["payload_bytes"] == 2 * 65 + 4 + 8


@pytest.mark.parametrize("layer", [
    {"shape": [1]}, {"shape": [0, 3]}, {"shape": [1, True]}, {"shape": [-1, 2]},
    {"shape": [1, 2], "unused": 1}, {"shape": [1, 2], "all_inputs_zero": "false"},
])
def test_invalid_dimensions_or_fallback_flags_are_rejected(layer):
    with pytest.raises(ValueError):
        AffineInt4Layout.from_layer(layer, method="awq", group_size=128)


@pytest.mark.parametrize("change", ["shape", "dtype", "duplicate", "missing", "extra", "fallback"])
def test_inventory_rejects_mismatched_metadata_without_loading_tensors(change):
    record = {"format": FORMAT, "method": "awq", "bits": 4, "group": 128, "layers": {"p": {"shape": [2, 129]}}}
    specs = AffineInt4Layout(2, 129, awq=True).tensor_specs("p")
    rows = [{"name": name, "dtype": dtype, "shape": list(shape)} for name, (dtype, shape) in specs.items()]
    validate_inventory(record, rows)
    if change == "shape":
        rows[0]["shape"] = [2, 64]
    elif change == "dtype":
        rows[0]["dtype"] = "I8"
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "extra":
        rows.append(dict(rows[0], name="foreign.weight"))
    else:
        record["layers"]["p"]["unused"] = True
    with pytest.raises(ValueError, match="inventory"):
        validate_inventory(record, rows)


def test_little_nibble_order_and_shape_checked_before_padding():
    torch = pytest.importorskip("torch")
    layout = AffineInt4Layout(2, 3, 2)
    codes = torch.tensor([[2, 1, 15], [6, 8, 10]], dtype=torch.uint8)
    scales, zeros = torch.ones(2, 2), torch.zeros(2, 2)
    tensors = encode_layer("p", layout, codes, scales, zeros)
    assert tensors["p.qweight"].tolist() == [[0x12, 0x0F], [0x86, 0x0A]]
    assert torch.equal(unpack(tensors["p.qweight"], 3), codes)
    with pytest.raises(ValueError, match="code geometry"):
        encode_layer("p", layout, torch.zeros((2, 4)), scales, zeros)
    tensors["p.qweight"][0, -1] |= 0x80
    with pytest.raises(ValueError, match="affine values"):
        decode_layer(tensors, "p", (2, 3), 2, awq=False)


def test_awq_fallback_layout_is_shared_by_ptq_reload_and_qat(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from ovlab_quantization_standard.asymmetric import calibrate
    from ovlab_quantization_standard.asymmetric_qat import FixedAsymmetricQAT

    model = torch.nn.ModuleDict({name: torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
                                 for name in ("active", "zero", "unused")})
    from copy import deepcopy
    original = deepcopy(model)
    sample = torch.tensor([[1., 2., 3.]], dtype=torch.bfloat16)

    def forward(_):
        model["active"](sample)
        model["zero"](torch.zeros_like(sample))

    tensors, record = calibrate(model, forward, 1, "awq", targets=model.keys(), block_of=lambda _: "a", log=lambda _: None)
    assert {name for name in tensors if name.endswith(".awq_scale")} == {"active.awq_scale"}
    assert record["layers"]["zero"]["all_inputs_zero"] and record["layers"]["unused"]["unused"]
    path = tmp_path / "weights.safetensors"
    save_file(tensors, str(path))
    validate_inventory(record, inspect_safetensors(path))
    apply(original, tensors, record, targets=model.keys(), method="awq", group=128)
    qat = FixedAsymmetricQAT(128)
    reencoded = {}
    for name in model.keys():
        assert torch.equal(model[name].weight, original[name].weight)
        values = qat.initialize(tensors, name, (2, 3), method="awq", layer=record["layers"][name], device="cpu")
        assert torch.equal(qat.fake_quantize(*values), model[name].weight)
        reencoded.update(qat.encode(*values, name=name))
    assert reencoded.keys() == tensors.keys()
    assert all(torch.equal(value, reencoded[name]) for name, value in tensors.items())
    with pytest.raises(ValueError, match="unexpected awq_scale"):
        qat.initialize({**tensors, "zero.awq_scale": torch.ones(3)}, "zero", (2, 3), method="awq",
                       layer=record["layers"]["zero"], device="cpu")


@pytest.mark.parametrize("kind", ["qweight", "zeros", "scales", "awq_scale"])
def test_affine_finalizer_rejects_noncanonical_values(tmp_path, kind):
    torch = pytest.importorskip("torch")
    save = pytest.importorskip("safetensors.torch").save_file
    from ovlab_policy_sdk.affine_int4 import inspect_payload

    record = {"format": FORMAT, "method": "awq", "bits": 4, "group": 2, "layers": {"p": {"shape": [2, 3]}}}
    tensors = encode_layer("p", AffineInt4Layout(2, 3, 2, True), torch.ones(2, 3),
                           torch.ones(2, 2), torch.zeros(2, 2), torch.ones(3))
    path = tmp_path / "weights.safetensors"
    save(tensors, str(path))
    assert len(inspect_payload(path, record)) == 4
    tensors["p." + kind].view(-1)[-1] = 16 if kind in {"qweight", "zeros"} else 0
    save(tensors, str(path))
    with pytest.raises(ValueError, match="padding|zero point|scale"):
        inspect_payload(path, record)


@pytest.mark.parametrize("value", [-1, 16, 256, 1.5, float("nan")])
def test_affine_encoder_rejects_lossy_conversion(value):
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="integers"):
        encode_layer("p", AffineInt4Layout(1, 1), torch.tensor([[value]]), torch.ones(1, 1), torch.zeros(1, 1))

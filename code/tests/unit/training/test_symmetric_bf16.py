"""One symmetric layout for packing, Torch-free verification and reload."""
from io import BytesIO
import subprocess
import sys

import pytest

from ovlab_policy_sdk.quantization import QuantizedLinearLayout
from ovlab_policy_sdk.symmetric_bf16 import (
    _validate_packed, decode_layer, encode_layer, fixed_weights_sha256, inspect_payload, tensor_sha256,
)


def _sample(bits):
    torch = pytest.importorskip("torch")
    layout = QuantizedLinearLayout(3, 5, bits, None, True)
    codes = torch.arange(-7, 8).reshape(layout.weight_shape).clamp(-layout.bound, layout.bound).to(torch.int8)
    scales = torch.tensor([[.25], [.125], [.5]], dtype=torch.bfloat16)
    bias = torch.arange(3, dtype=torch.bfloat16)
    tensors, dense = encode_layer(codes, scales, bias, layout, prefix="block.0")
    assert torch.equal(dense, codes * scales)
    return layout, tensors, (codes, scales, bias, dense)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_symmetric_payload_round_trip_and_fixed_weights(tmp_path, bits):
    save = pytest.importorskip("safetensors.torch").save_file
    layout, tensors, expected = _sample(bits)
    for actual, reference in zip(decode_layer(tensors, layout, prefix="block.0"), expected, strict=True):
        assert actual.dtype == reference.dtype and actual.equal(reference)
    path = tmp_path / "weights.safetensors"
    layouts = {"block.0": layout}
    save(tensors, str(path))
    inventory = inspect_payload(path, layouts, bias_sha256={"block.0": tensor_sha256(expected[2])})
    assert sum(row["byte_range"][1] - row["byte_range"][0] for row in inventory) == layout.byte_accounting()["payload_bytes"]
    fixed = fixed_weights_sha256(path, layouts)
    tensors["block.0.codes"].zero_()
    save(tensors, str(path))
    assert fixed_weights_sha256(path, layouts) == fixed
    tensors["block.0.scales"].mul_(2)
    save(tensors, str(path))
    assert fixed_weights_sha256(path, layouts) != fixed


def test_symmetric_inspection_needs_no_tensor_runtime(tmp_path):
    save = pytest.importorskip("safetensors.torch").save_file
    layout, tensors, _ = _sample(3)
    path = tmp_path / "weights.safetensors"
    save(tensors, str(path))
    subprocess.run([sys.executable, "-c", f"""
from pathlib import Path
import sys
from ovlab_policy_sdk.quantization import QuantizedLinearLayout
from ovlab_policy_sdk.symmetric_bf16 import inspect_payload
assert len(inspect_payload(Path({str(path)!r}), {{"block.0": {layout!r}}})) == 3
assert not {{"torch", "numpy", "safetensors"}}.intersection(sys.modules)
"""], check=True)


@pytest.mark.parametrize("error", ["reserved", "padding", "positive", "bias", "inventory"])
def test_symmetric_inspection_rejects_malformed_values(tmp_path, error):
    save = pytest.importorskip("safetensors.torch").save_file
    layout, tensors, expected = _sample(3)
    if error == "reserved":
        tensors["block.0.codes"][0] = 4
    elif error == "padding":
        tensors["block.0.codes"][-1] |= 128
    elif error == "positive":
        tensors["block.0.scales"][1, 0] = -1
    elif error == "bias":
        tensors["block.0.bias"].add_(1)
    else:
        tensors["block.0.scales"] = tensors["block.0.scales"].flatten()
    path = tmp_path / "weights.safetensors"
    save(tensors, str(path))
    with pytest.raises(ValueError, match=error):
        inspect_payload(path, {"block.0": layout}, bias_sha256={"block.0": tensor_sha256(expected[2])})


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_reserved_code_straddling_byte_boundary_in_last_block(bits):
    layout = QuantizedLinearLayout(1, 8 * 32768 + 8, bits)
    block = bytes([255]) * (bits * 32768)  # all -1 codes
    _validate_packed(BytesIO(block + bytes(bits)), layout)
    for index in range(8):
        reserved = 1 << (bits * (index + 1) - 1)
        with pytest.raises(ValueError, match="reserved"):
            _validate_packed(BytesIO(block + reserved.to_bytes(bits, "little")), layout)

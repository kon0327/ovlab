"""The host contract is importable without GPUs. Explicit packed mode never falls back."""
import subprocess
import sys

import pytest

from ovlab_policy_sdk.affine_inference import AffineInference
from ovlab_policy_sdk import affine_int4 as codec


def test_host_configuration_loads_without_accelerator_dependencies():
    subprocess.run([sys.executable, "-c", """
import sys
from ovlab_policy_sdk.affine_inference import AffineInference
spec = AffineInference.parse({"backend": "triton_tdequant", "cuda_graphs": True})
spec.validate(method="gptq", group=128, device="cuda:1", dtype="bfloat16")
assert not {"torch", "triton", "tensorflow"}.intersection(sys.modules)
"""], check=True)


@pytest.mark.parametrize("config", [
    {"backend": "unknown"}, {"backend": "triton_tdequant", "cuda_graphs": 1},
    {"cuda_graphs": True}, {"require_full_coverage": False}, {"bits": 4}, None,
])
def test_reject_ambiguous_deployment(config):
    with pytest.raises(ValueError):
        AffineInference.parse(config)


@pytest.mark.parametrize("change", [{"device": "cpu"}, {"device": "cuda:abc"}, {"dtype": "float16"},
                                    {"method": "awq"}, {"method": "rtn"}, {"group": 64}])
def test_packed_contract_is_specific_to_gptq_bf16_cuda(change):
    settings = dict(method="gptq", group=128, device="cuda", dtype="bfloat16")
    with pytest.raises(ValueError):
        AffineInference("triton_tdequant").validate(**{**settings, **change})


def fixture(torch, device):
    layer = torch.nn.Linear(129, 5, device=device, dtype=torch.bfloat16)
    model = torch.nn.Sequential(torch.nn.Sequential(layer)).eval()
    layout = codec.AffineInt4Layout(5, 129)
    tensors = codec.encode_layer("0.0", layout, torch.arange(5 * 129).reshape(5, 129) % 16,
                                 torch.full((5, 2), 0.125), torch.arange(10).reshape(5, 2))
    info = {"shape": [5, 129], "merged_weight_norm": float(layer.weight.float().norm()),
            **codec.merged_linear_identity(layer)}
    return model, tensors, {"method": "gptq", "bits": 4, "group": 128, "format": codec.FORMAT,
                            "merged_identity": codec.MERGED_IDENTITY, "layers": {"0.0": info}}


def test_preflight_validates_payload_and_source_before_mutation():
    torch = pytest.importorskip("torch")
    model, tensors, record = fixture(torch, "cpu")
    layer = model[0][0]
    spec = AffineInference("triton_tdequant")
    with pytest.raises(ValueError, match="requires CUDA"):
        spec.apply(model, tensors, record, targets=["0.0"])
    with pytest.raises(ValueError, match="expected targets"):
        spec.apply(model, tensors, record, targets=["0.0", "extra"])
    with pytest.raises(ValueError, match="invalid zeros"):
        spec.apply(model, {**tensors, "0.0.zeros": torch.ones(3)}, record, targets=["0.0"])
    with torch.no_grad():
        layer.bias.add_(1)
    with pytest.raises(ValueError, match="weight or bias"):
        spec.apply(model, tensors, record, targets=["0.0"])
    assert model[0][0] is layer


@pytest.mark.gpu
def test_ragged_bias_replay_multiple_shapes_and_cleanup():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native CUDA BF16")
    pytest.importorskip("triton")
    from copy import deepcopy
    from ovlab_policy_sdk.inference_graphs import GraphBlocks

    model, tensors, record = fixture(torch, "cuda")
    reference = deepcopy(model)
    AffineInference().apply(reference, tensors, record, targets=["0.0"])
    packed = AffineInference("triton_tdequant", cuda_graphs=True)
    model.register_buffer("alias", model[0][0].weight.detach())
    with pytest.raises(ValueError, match="shared"):
        packed.apply(model, tensors, record, targets=["0.0"], graph_targets=["0"])
    del model.alias
    report = packed.apply(model, tensors, record, targets=["0.0"], graph_targets=["0"])
    assert report["replaced_layers"] == 1 and not list(model.parameters())
    assert torch.equal(model[0][0].dequantize(), reference[0][0].weight)
    outputs = []
    with torch.inference_mode():
        for size in (3, 5, 3, 7, 5):
            x = torch.randn(1, size, 129, dtype=torch.bfloat16, device="cuda")
            outputs.append((reference(x), model(x)))
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in outputs)
    assert report["cuda_graphs"] == {"blocks": 1, "graphs": 2, "replays": 4, "eager_calls": 1}
    GraphBlocks.remove(model)
    assert "forward" not in vars(model[0])
    model[0][0].codes = model[0][0].codes[:, :-1].contiguous()
    with pytest.raises(ValueError, match="packed INT4 buffers"):
        model[0][0].dequantize()


@pytest.mark.gpu
def test_graph_replay_preserves_input_semantics_and_rejects_rebound_buffers():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from ovlab_policy_sdk.inference_graphs import GraphBlocks

    streams = set()

    class Block(torch.nn.Module):
        def forward(self, x, *, cache=False):
            streams.add(torch.cuda.current_stream())
            return x * x.stride(-1) + self.offset + int(cache)

    model = torch.nn.Sequential(Block()).cuda().eval()
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    model[0].register_buffer("offset", torch.ones_like(x[:4]))
    graphs = GraphBlocks(model, ["0"], x.device)
    graphs.install()
    with torch.inference_mode():
        assert torch.equal(model(x[::2]), x[::2] * 2 + 1)
        assert torch.equal(model(x[:1].expand(4)), torch.ones_like(x[:4]))
        streams.clear()
        assert torch.equal(model[0](x[:4], cache=False), x[:4] + 1)
        assert torch.equal(model[0](x[:4], cache=True), x[:4] + 2)
        assert torch.equal(model[0](x[4:], cache=True), x[4:] + 2)
        assert len(streams) == 1 and torch.cuda.current_stream() not in streams
        assert graphs.stats == {"blocks": 1, "graphs": 2, "replays": 3, "eager_calls": 2}
        model[0].offset = torch.zeros_like(x[:4])
        with pytest.raises(RuntimeError, match="changed"):
            model[0](x[:4], cache=True)
    GraphBlocks.remove(model)
    assert torch.equal(model(x[:4]), x[:4])

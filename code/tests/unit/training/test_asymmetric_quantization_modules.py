from copy import deepcopy
from pathlib import Path

import pytest

from ovlab_benchctl.training_quantization import freeze_training_quantizer, plan_quantizer, training_quantizer

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[4]


class Consumer:
    def validate_quantizer(self, profile, definition, settings):
        assert definition.format == "int4-asym-group/v1"
        assert settings["group_size"] == 128


def _runtime(tmp_path, method, mode="ptq"):
    provider = f"module:quantization:quantization-standard/{method}-asymmetric"
    profile = {"training": {"mode": mode, "quantizer": {"provider": provider}}}
    selection = plan_quantizer(ROOT, profile, Consumer())
    artifact = freeze_training_quantizer(ROOT, selection, tmp_path)
    plan = {"scientific": {"quantizer": selection}, "execution": {"quantizer_artifact_sha256": artifact.sha256}}
    return training_quantizer(plan, artifact.path, create=True)


def _tiny():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(137, 8, dtype=torch.bfloat16)
            self.v_proj = torch.nn.Linear(137, 8, dtype=torch.bfloat16)
            self.out = torch.nn.Linear(8, 3, dtype=torch.bfloat16)
            self.unused = torch.nn.Linear(137, 2, dtype=torch.bfloat16)

        def forward(self, batch):
            return self.out(torch.nn.functional.gelu(self.q_proj(batch) + self.v_proj(batch)))

    return Tiny()


TARGETS = ("q_proj", "v_proj", "out", "unused")


def _calibrate(tmp_path, method):
    with torch.random.fork_rng():
        torch.manual_seed(7)
        base = _tiny()
        samples = torch.randn(4, 9, 137, dtype=torch.bfloat16)
        samples[:, :, 2] = 0
    work = deepcopy(base)
    runtime = _runtime(tmp_path, method)
    tensors, record = runtime.calibrate(
        work, lambda index: work(samples[index]), len(samples) if method != "rtn" else 0,
        targets=TARGETS, block_of=lambda _: "block", skip_clip=("q_proj",), log=lambda _: None)
    return runtime, base, work, samples, tensors, record


@pytest.mark.parametrize("method", ["rtn", "gptq", "awq"])
def test_frozen_asymmetric_providers_reload_ragged_linear_weights(tmp_path, method):
    runtime, base, work, samples, tensors, record = _calibrate(tmp_path, method)
    assert tensors["q_proj.qweight"].shape == (8, 69)
    assert tensors["q_proj.scales"].shape == (8, 2)
    assert tensors["q_proj.scales"].dtype == torch.float16
    assert tensors["q_proj.zeros"].dtype == torch.uint8
    if method != "rtn":
        assert record["input_groups"] == [["q_proj", "v_proj"], ["out"]]
        assert record["unused"] == ["unused"]
    if method == "awq":
        assert torch.equal(tensors["q_proj.awq_scale"], tensors["v_proj.awq_scale"])
        assert tensors["q_proj.awq_scale"][2].item() == 1
        assert not record["layers"]["q_proj"]["clipped"]
        assert record["layers"]["v_proj"]["clipped"]
    reloaded = deepcopy(base)
    runtime.apply(reloaded, tensors, record, targets=TARGETS)
    for name in TARGETS:
        assert torch.equal(reloaded.get_submodule(name).weight, work.get_submodule(name).weight)
    assert torch.equal(work(samples[0]), reloaded(samples[0]))
    wrong = {**tensors, "unused.zeros": torch.full_like(tensors["unused.zeros"], 16)}
    with pytest.raises(ValueError, match="invalid affine values"):
        runtime.apply(base, wrong, record, targets=TARGETS)
    assert not torch.equal(base.q_proj.weight, work.q_proj.weight)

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


def test_merged_identity_rejects_equal_norm_changes_before_applying(tmp_path):
    from ovlab_policy_sdk.affine_int4 import MERGED_IDENTITY, merged_linear_identity

    runtime, base, _, _, tensors, record = _calibrate(tmp_path, "rtn")
    assert record["merged_identity"] == MERGED_IDENTITY
    before = base.q_proj.weight.detach().clone()
    original = merged_linear_identity(base.out)
    with torch.no_grad():
        base.out.weight[:, 1:].neg_()
    assert original["merged_probe_sha256"] == merged_linear_identity(base.out)["merged_probe_sha256"]
    with pytest.raises(ValueError, match="different merged weight"):
        runtime.apply(base, tensors, record, targets=TARGETS)
    assert torch.equal(before, base.q_proj.weight)
    with torch.no_grad():
        base.out.weight[:, 1:].neg_()
        base.out.bias.add_(1)
    with pytest.raises(ValueError, match="bias"):
        runtime.apply(base, tensors, record, targets=TARGETS)
    legacy = deepcopy(record)
    legacy.pop("merged_identity")
    with pytest.raises(ValueError, match="missing merged"):
        runtime.apply(base, tensors, legacy, targets=TARGETS)
    for layer in legacy["layers"].values():
        layer.pop("merged_weight_sha256")
        layer.pop("merged_probe_sha256")
    with pytest.raises(ValueError, match="missing merged"):
        runtime.apply(base, tensors, legacy, targets=TARGETS)
    assert torch.equal(before, base.q_proj.weight)


def test_merged_identity_canonicalizes_layout_but_preserves_dtype_and_shape():
    from ovlab_policy_sdk.affine_int4 import merged_linear_identity

    layer = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
    baseline = merged_linear_identity(layer)
    layer.weight = torch.nn.Parameter(layer.weight.t().contiguous().t())
    assert not layer.weight.is_contiguous()
    assert merged_linear_identity(layer) == baseline
    assert merged_linear_identity(layer.float())["merged_weight_sha256"] != baseline["merged_weight_sha256"]
    layer.weight = torch.nn.Parameter(layer.weight.bfloat16().reshape(3, 2))
    assert merged_linear_identity(layer)["merged_weight_sha256"] != baseline["merged_weight_sha256"]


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


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_asymmetric_qat_preserves_lattice_and_awq_on_reload(tmp_path, method):
    from ovlab_policy_sdk.training_optimization import LearningRateSchedule
    from ovlab_policy_sdk.training_resume import TrainingRecovery, recovery_lock

    runtime, base, work, samples, tensors, record = _calibrate(tmp_path, method)
    qat = _runtime(tmp_path, "qat-fixed", "qat")
    name = "q_proj"
    layer = work.get_submodule(name)
    parameters = qat.initialize(tensors, name, layer.weight.shape, method=method,
                                layer=record["layers"][name], device=layer.weight.device)
    master, *fixed = parameters
    master.requires_grad_()
    before = qat.encode(master, *fixed, name=name)
    assert all(torch.equal(value, tensors[key]) for key, value in before.items())
    assert torch.equal(qat.fake_quantize(master, *fixed), layer.weight)
    optimizer = torch.optim.AdamW([master], lr=0.07)
    schedule = LearningRateSchedule(3, "cosine", warmup_steps=1, min_lr_ratio=0.1)

    def update(parameter, state, step):
        state.param_groups[0]["lr"] = 0.07 * schedule.factor(step)
        state.zero_grad(set_to_none=True)
        fake = torch.nn.functional.linear(samples[step - 1], qat.fake_quantize(parameter, *fixed), layer.bias)
        fake.float().square().mean().backward()
        state.step()

    update(master, optimizer, 1)
    assert master.grad.dtype == torch.float32 and master.grad.abs().sum() > 0
    contract = {"method": method, "schedule": schedule.document()}
    recovery = TrainingRecovery(tmp_path, contract, every_steps=1)
    (tmp_path / "metrics.jsonl").touch()
    with recovery_lock(tmp_path):
        recovery.checkpoint(1, lambda path: torch.save({"master": master.detach(), "optimizer": optimizer.state_dict()}, path))
    for step in (2, 3):
        update(master, optimizer, step)
    with recovery_lock(tmp_path):
        point = TrainingRecovery(tmp_path, contract, every_steps=1).restore()
    saved = torch.load(point.path, weights_only=True)
    resumed = saved["master"].requires_grad_()
    resumed_optimizer = torch.optim.AdamW([resumed])
    resumed_optimizer.load_state_dict(saved["optimizer"])
    for step in range(point.step + 1, 4):
        update(resumed, resumed_optimizer, step)
    assert torch.equal(master, resumed)
    assert optimizer.param_groups[0]["lr"] == resumed_optimizer.param_groups[0]["lr"]
    updated = qat.encode(master, *fixed, name=name)
    resumed_tensors = qat.encode(resumed, *fixed, name=name)
    assert all(torch.equal(value, resumed_tensors[key]) for key, value in updated.items())
    runtime.apply(base, {**tensors, **updated}, record, targets=TARGETS)
    assert torch.equal(base.q_proj.weight, qat.fake_quantize(master, *fixed))
    for key in before.keys() - {f"{name}.qweight"}:
        assert torch.equal(before[key], updated[key])

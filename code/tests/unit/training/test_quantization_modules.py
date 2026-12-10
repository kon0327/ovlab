from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from ovlab_benchctl.errors import ConfigCompatibilityError
from ovlab_benchctl.training_errors import TrainingPlanError, TrainingRuntimeError
from ovlab_benchctl.training_quantization import freeze_training_quantizer, plan_quantizer, training_quantizer
from ovlab_policy_sdk.training import TrainingPlugin


ROOT = Path(__file__).resolve().parents[4]
PROVIDER = "module:quantization:quantization-standard/"


class Consumer:
    def validate_quantizer(self, profile, definition, settings):
        assert definition.format == "symmetric-bf16-group/v1"
        assert settings["bits"] == 3


def _profile(provider, mode="ptq", **settings):
    return {"training": {"mode": mode, "quantizer": {
        "provider": PROVIDER + provider, "settings": {"bits": 3, "group_size": 4, **settings}}}}


def _freeze(tmp_path, profile):
    selection = plan_quantizer(ROOT, profile, Consumer())
    frozen = freeze_training_quantizer(ROOT, selection, tmp_path)
    return {"scientific": {"quantizer": selection}, "execution": {"quantizer_artifact_sha256": frozen.sha256}}, frozen


def test_host_selection_does_not_import_torch():
    subprocess.run([sys.executable, "-c", f"""
import sys
from ovlab_benchctl.training_quantization import plan_quantizer
class Plugin:
    def validate_quantizer(self, *args): pass
profile = {repr(_profile('gptq-symmetric'))}
assert plan_quantizer({str(ROOT)!r}, profile, Plugin())['definition']['method'] == 'gptq'
assert 'torch' not in sys.modules
"""], check=True)


def test_planning_checks_mode_settings_and_consumer():
    class Unsupported:
        validate_quantizer = TrainingPlugin.validate_quantizer

    with pytest.raises(TrainingPlanError, match="does not support quantization"):
        plan_quantizer(ROOT, _profile("gptq-symmetric"), Unsupported())
    with pytest.raises(TrainingPlanError, match="training.mode"):
        plan_quantizer(ROOT, _profile("qat-fixed-symmetric"), Consumer())
    with pytest.raises(TrainingPlanError, match="bits"):
        plan_quantizer(ROOT, _profile("rtn-symmetric", bits=True), Consumer())
    with pytest.raises(TrainingPlanError, match="missing|unknown|not declared"):
        plan_quantizer(ROOT, _profile("missing"), Consumer())


def test_worker_rejects_mismatched_selection_and_artifact(tmp_path):
    plan, frozen = _freeze(tmp_path, _profile("rtn-symmetric"))
    changed = deepcopy(plan)
    changed["scientific"]["quantizer"]["config"]["settings"]["bits"] = 4
    with pytest.raises(TrainingRuntimeError, match="differs"):
        training_quantizer(changed, frozen.path, create=True)
    changed = deepcopy(plan)
    changed["execution"]["quantizer_artifact_sha256"] = "0" * 64
    with pytest.raises(ConfigCompatibilityError, match="identity mismatch"):
        training_quantizer(changed, frozen.path, create=True)


@pytest.mark.parametrize("method", ["rtn", "gptq"])
def test_frozen_provider_quantizes_a_linear_model_bitwise(tmp_path, method):
    torch = pytest.importorskip("torch")
    from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear, gptq_quantize, rtn_quantize

    plan, frozen = _freeze(tmp_path, _profile(f"{method}-symmetric"))
    runtime = training_quantizer(plan, frozen.path, create=True)
    layer = torch.nn.Linear(8, 3, bias=False, dtype=torch.bfloat16)
    layout = QuantizedLinearLayout(3, 8, 3, 4)
    features = torch.randn(32, 8)
    moment = features.T @ features if method == "gptq" else None
    codes, scales = runtime.quantize(layer.weight, layout, moment)
    reference = rtn_quantize(layer.weight, layout) if moment is None else gptq_quantize(layer.weight, moment, layout)
    assert layout.pack(codes.numpy().ravel()) == layout.pack(reference[0].numpy().ravel())
    assert torch.equal(scales, reference[1])
    with torch.no_grad():
        layer.weight.copy_(dequantize_linear(codes, scales, layout))
    expected = torch.nn.functional.linear(features.bfloat16(), dequantize_linear(*reference, layout))
    assert torch.equal(layer(features.bfloat16()), expected)


def test_frozen_qat_matches_reload_and_propagates_gradients(tmp_path):
    torch = pytest.importorskip("torch")
    from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear, gptq_quantize

    plan, frozen = _freeze(tmp_path, _profile("qat-fixed-symmetric", "qat"))
    runtime = training_quantizer(plan, frozen.path, create=True)
    layout = QuantizedLinearLayout(3, 8, 3, 4)
    codes, scales = gptq_quantize(torch.randn(3, 8), torch.eye(8), layout)
    master = runtime.master_from_codes(codes, scales, layout).requires_grad_()
    assert torch.equal(runtime.fake_quantize(master, scales, layout), dequantize_linear(codes, scales, layout))
    optimizer = torch.optim.AdamW([master], lr=0.07)
    runtime.fake_quantize(master, scales, layout).float().square().sum().backward()
    assert master.grad.dtype == torch.float32 and master.grad.abs().sum() > 0
    optimizer.step()
    exported = runtime.encode(master, scales, layout)
    assert torch.equal(runtime.fake_quantize(master, scales, layout), dequantize_linear(exported, scales, layout))

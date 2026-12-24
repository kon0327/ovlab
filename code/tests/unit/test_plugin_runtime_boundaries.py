"""Plugin declarations cannot replace selected module code or image proof."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ovlab_execution_sdk import RuntimeRequirements
from ovlab_benchctl.compose_execution import ComposeDeployment
from ovlab_benchctl.evaluation_plan import EvaluationDeploymentError
from ovlab_benchctl.errors import ConfigCompatibilityError
from ovlab_benchctl.plugin_mounts import validate_runtime_environment, validate_runtime_mounts


ROOT = Path(__file__).resolve().parents[3]
RESERVED = ("OVLAB_METRIC_EXECUTION", "OVLAB_MODULE_ARTIFACT_ROOT", "OVLAB_MODULE_STORE")


@pytest.mark.parametrize("key", RESERVED)
def test_adapter_mount_environment_cannot_replace_module_execution_controls(tmp_path, key):
    with pytest.raises(ConfigCompatibilityError, match="reserved"):
        validate_runtime_mounts([{"source": str(tmp_path), "target": "/adapters/custom", "environment": key}])


@pytest.mark.parametrize("target", [
    "/opt/ovlab/module-artifact", "/opt/ovlab/module-artifact/sources", "/opt/ovlab",
    "/usr/share/ovlab", "/usr/share/ovlab/module-image.json", "/usr/share",
])
@pytest.mark.parametrize("protect_tmp", [True, False])
def test_plugin_mount_cannot_shadow_module_artifact_or_image_proof(tmp_path, target, protect_tmp):
    with pytest.raises(ConfigCompatibilityError, match="reserved"):
        validate_runtime_mounts([{"source": str(tmp_path), "target": target}], protect_tmp=protect_tmp)


@pytest.mark.parametrize("key", (*RESERVED, "OVLAB_ROOT", "OVLAB_EXTENSION_REGISTRY", "OVLAB_CHECKPOINT_SHA256",
                                 "OVLAB_TRAIN_PAUSE_TOKEN", "OVLAB_GPU_POOL", "CUDA_VISIBLE_DEVICES",
                                 "NVIDIA_VISIBLE_DEVICES", "OVLAB_ROLLOUT_ENDPOINTS", "OVLAB_ROLLOUT_STORE"))
def test_benchmark_environment_cannot_replace_core_image_environment(key):
    with pytest.raises(ConfigCompatibilityError, match="reserved"):
        validate_runtime_environment({key: "/adapters/spoofed"})


def test_benchmark_owned_environment_is_accepted():
    assert validate_runtime_environment({"MUJOCO_GL": "egl", "custom_lib_flag": "value"}) == {
        "MUJOCO_GL": "egl", "custom_lib_flag": "value"}


def deployment(monkeypatch, *, environment=None, mounts=()):
    owner = ComposeDeployment(ROOT, environment={})
    plugin = SimpleNamespace(descriptor={"deployment": {
        "policy_service": "policy-example", "profile": "example", "image": "example-policy:local",
        "image_env": "OVLAB_POLICY_IMAGE", "gpu": False}})
    benchmark = SimpleNamespace(descriptor={"deployment": {
        "benchmark_service": "benchmark-example", "image": "example-benchmark:local",
        "image_env": "OVLAB_BENCHMARK_IMAGE"}})
    plugin.implementation = SimpleNamespace(execution_requirements=lambda *args: None)
    monkeypatch.setattr(owner, "_policy_document", lambda *args: {})
    monkeypatch.setattr(owner, "_plugin", lambda *args: plugin)
    monkeypatch.setattr(owner, "_benchmark", lambda *args: benchmark)
    runtime = SimpleNamespace(environment=environment or {}, mounts=mounts, requires_gpu=False)
    monkeypatch.setattr(owner, "_benchmark_runtime", lambda *args: (runtime, RuntimeRequirements(gpu=False)))
    return owner


@pytest.mark.parametrize("key", (*RESERVED, "OVLAB_ROOT"))
def test_compose_rejects_benchmark_override_even_when_key_is_not_in_service_dict(monkeypatch, key):
    owner = deployment(monkeypatch, environment={key: "/adapters/spoofed"})
    with pytest.raises(EvaluationDeploymentError, match="reserved"):
        owner.service_spec(SimpleNamespace())


def test_compose_rejects_adapter_env_spoof_before_benchmark_control(monkeypatch, tmp_path):
    owner = deployment(monkeypatch)
    monkeypatch.setattr(owner, "_benchmark_runtime", lambda *args: pytest.fail("spoof must be rejected before control hooks"))
    with pytest.raises(ConfigCompatibilityError, match="reserved"):
        owner.service_spec(SimpleNamespace(), [
            {"source": str(tmp_path), "target": "/adapters/custom", "environment": "OVLAB_METRIC_EXECUTION"}])


def test_compose_rejects_benchmark_mount_over_image_proof(monkeypatch, tmp_path):
    mount = SimpleNamespace(source=str(tmp_path), target="/usr/share/ovlab",
                            required_files=(), read_only=True)
    owner = deployment(monkeypatch, mounts=(mount,))
    with pytest.raises(ConfigCompatibilityError, match="reserved"):
        owner.service_spec(SimpleNamespace())



def test_compose_respects_private_executable_tmp_only_for_requested_policy(monkeypatch):
    owner = deployment(monkeypatch)
    plan = SimpleNamespace()
    assert "noexec" in owner.service_spec(plan)["services"]["policy-example"]["tmpfs"][0]
    owner._plugin(plan).implementation.execution_requirements = lambda *args: RuntimeRequirements(temporary_exec=True)
    services = owner.service_spec(plan)["services"]
    assert ":rw,exec,nosuid,nodev," in services["policy-example"]["tmpfs"][0]
    assert "noexec" in services["benchmark-example"]["tmpfs"][0]

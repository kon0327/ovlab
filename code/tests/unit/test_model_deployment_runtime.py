"""A standalone policy service uses the same plugin contract as evaluation."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ovlab_benchctl import model_deployment, policy_plugins
from ovlab_benchctl.errors import ConfigCompatibilityError
from ovlab_execution_sdk import ExecutionCompatibilityError, RuntimeMount, RuntimeRequirements


@pytest.fixture
def service(monkeypatch, tmp_path):
    policy = {"type": "example", "settings": {"runtime": {"quantization": "none"}, "input": {}}}
    builder = SimpleNamespace(
        load_component=lambda ref, kind: policy if kind == "policy" else {"components": {"policy": "example"}},
        references=SimpleNamespace(portable=lambda target: target.removeprefix("configs/")),
    )
    monkeypatch.setattr(model_deployment, "ConfigBundleBuilder", lambda root: builder)
    hooks = SimpleNamespace(runtime_mounts=lambda *args: [], execution_requirements=lambda *args: None)
    plugin = SimpleNamespace(descriptor={"deployment": {"gpu": True}}, implementation=hooks)
    monkeypatch.setattr(policy_plugins, "plugin_for_type", lambda *args, **kwargs: plugin)
    owner = model_deployment.ModelDeployment(tmp_path, environment={})
    plan = model_deployment.ModelDeploymentPlan(
        deployment_id="example", target="configs/deploy/example.yaml", role="example", image="example:local",
        build=False, host="127.0.0.1", port=8000, container_port=8000, restart="no", readiness_timeout_s=30,
        gpu="device=1", quantization="int4", quantization_override="int4", offline=True,
        local_profile=None, state_directory=str(tmp_path), config_hash="a" * 64, bundle_sha256="b" * 64,
    )
    return owner, plan, hooks


def test_standalone_worker_negotiates_jit_and_merges_read_only_mounts(service, tmp_path):
    owner, plan, hooks = service
    plan = replace(plan, policy_input_shape=(224, 224, 3))
    hooks.runtime_mounts = lambda *args: [
        {"source": str(tmp_path), "target": "/adapters", "environment": "ADAPTER_DIR"}]

    def requirements(policy, root, environment):
        assert policy["settings"]["runtime"]["quantization"] == "int4"
        assert policy["settings"]["input"]["shape"] == [224, 224, 3]
        return RuntimeRequirements(
            gpu=True, temporary_exec=True, environment={"HOME": "/tmp/home", "TRITON_CACHE_DIR": "/tmp/cache"},
            mounts=(RuntimeMount(str(tmp_path), "/adapters"),
                    RuntimeMount(str(tmp_path), "/weights", required_files=("model.bin",))),
        )

    hooks.execution_requirements = requirements
    preview = owner._command(plan)
    with pytest.raises(ConfigCompatibilityError, match="model.bin"):
        owner._runtime_requirements(plan, check_files=True)
    (tmp_path / "model.bin").touch()
    checked = owner._runtime_requirements(plan, check_files=True)
    command = owner._command(plan, requirements=checked)
    assert preview == command
    assert command[command.index("--tmpfs") + 1] == "/tmp:rw,exec,nosuid,nodev,size=512m,uid=10001,gid=10001,mode=0700"
    assert command[command.index("--user") + 1] == "10001:10001"
    assert command[command.index("--gpus") + 1] == "device=1"
    for argument in ("HOME=/tmp/home", "TRITON_CACHE_DIR=/tmp/cache", "ADAPTER_DIR=/adapters",
                     "HF_HUB_OFFLINE=1", "--read-only"):
        assert command.count(argument) == 1
    for target in ("/adapters", "/weights"):
        assert command.count(f"type=bind,source={tmp_path},target={target},readonly") == 1


def test_standalone_defaults_to_noexec_and_rejects_disabled_required_gpu(service):
    owner, plan, hooks = service
    with pytest.raises(ConfigCompatibilityError, match="GPU"):
        owner._command(replace(plan, gpu=None))
    hooks.execution_requirements = lambda *args: RuntimeRequirements()
    command = owner._command(plan)
    assert "--gpus" not in command
    assert ":rw,noexec," in command[command.index("--tmpfs") + 1]
    hooks.execution_requirements = lambda *args: RuntimeRequirements(environment={"NVIDIA_DRIVER_CAPABILITIES": "all"})
    with pytest.raises(ConfigCompatibilityError, match="overlaps"):
        owner._command(plan)


@pytest.mark.parametrize("variable", [
    "CUDA_VISIBLE_DEVICES", "OVLAB_LOCAL_PROFILE", "OVLAB_TRAIN_PAUSE_TOKEN", "NVIDIA_DRIVER_CAPABILITIES",
    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME",
])
@pytest.mark.parametrize("via_mount", [False, True])
def test_standalone_rejects_environment_overrides(service, tmp_path, variable, via_mount):
    owner, plan, hooks = service
    if via_mount:
        hooks.runtime_mounts = lambda *args: [
            {"source": str(tmp_path), "target": "/adapters", "environment": variable}]
    else:
        hooks.execution_requirements = lambda *args: RuntimeRequirements(gpu=True, environment={variable: "override"})
    with pytest.raises(ConfigCompatibilityError, match="reserved|overlaps"):
        owner._command(plan)


def test_standalone_rejects_conflicting_or_writable_mounts(service, tmp_path):
    owner, plan, hooks = service
    hooks.runtime_mounts = lambda *args: [
        {"source": str(tmp_path), "target": "/adapters", "environment": "ADAPTER_DIR"}]
    hooks.execution_requirements = lambda *args: RuntimeRequirements(environment={"ADAPTER_DIR": "/elsewhere"})
    with pytest.raises(ConfigCompatibilityError, match="mount binding"):
        owner._command(plan)
    hooks.execution_requirements = lambda *args: RuntimeRequirements(
        mounts=(RuntimeMount(str(tmp_path), "/weights", read_only=False),))
    with pytest.raises(ConfigCompatibilityError, match="read-only"):
        owner._command(plan)


@pytest.mark.parametrize("needs", [
    RuntimeRequirements(network_isolation=True), RuntimeRequirements(transports=("unix",)),
])
def test_standalone_refuses_policies_incompatible_with_tcp(service, needs):
    owner, plan, hooks = service
    hooks.execution_requirements = lambda *args: needs
    with pytest.raises(ExecutionCompatibilityError, match="TCP|tcp"):
        owner._command(plan)

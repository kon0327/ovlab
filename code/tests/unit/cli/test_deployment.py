"""Dependency-light tests for one-command Docker Compose orchestration."""

from __future__ import annotations

from helpers.extension_projects import copy_projects

from dataclasses import dataclass
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from ovlab_benchctl.compose_execution import ComposeDeployment, _ComposeProgressOutput
from ovlab_benchctl.deployment import EvaluationDeployment
from ovlab_benchctl.evaluation_plan import EvaluationDeploymentError, compose_commands
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.plugin_identity import PLUGIN_BUILD_LABEL, plugin_build_identity
from ovlab_benchctl.image_metadata import IMAGE_CONTRACT_LABEL


REPOSITORY = Path(__file__).resolve().parents[4]
OVLAB = REPOSITORY / "ovlab"
ENV_FILE = "deploy/compose/.env.example"
LORA = "configs/.tests/evaluation/openvla.yaml"
OFT = "configs/.tests/evaluation/oft.yaml"
_PREFLIGHT_IMAGES = ComposeDeployment._preflight_images
_PREFLIGHT_CONTRACTS = ComposeDeployment._preflight_contracts


def test_compose_evaluation_progress_redraws_on_host_terminal():
    class Terminal(StringIO):
        def isatty(self):
            return True

    terminal = Terminal()
    output = _ComposeProgressOutput(terminal, "benchmark")
    output.write("benchmark-1  | [Evaluation] [.....] 0/30 episode running\n")
    output.write("\x1b[32mbenchmark-1\x1b[0m  | [Evaluation] [=....] 1/30 episode running\n")
    output.write("benchmark-1  | [Evaluation] [=====] 30/30 episode completed\n")
    output.close()
    assert terminal.getvalue().count("\r[Evaluation]") == 3
    assert terminal.getvalue().count("\n") == 1
    assert "benchmark-1" not in terminal.getvalue()


def test_compose_progress_keeps_plain_logs_and_other_messages():
    stream = StringIO()
    output = _ComposeProgressOutput(stream, "benchmark")
    first = "benchmark-1  | [Evaluation] 1/3 episode running\n"
    second = "policy-openvla-quic-1  | loaded checkpoint\n"
    output.write(first)
    output.write(second)
    output.close()
    assert stream.getvalue() == first + second


def test_quic_adapter_override_requires_both_files_and_resolves_from_environment_file(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    env_file = tmp_path / "compose.env"
    env_file.write_text("OVLAB_QUIC_ADAPTER_HOST_PATH=adapter\n", encoding="utf-8")
    deployment = ComposeDeployment(REPOSITORY, environment={})
    plan = SimpleNamespace(profile="quic", env_file=str(env_file), experiment="configs/.tests/evaluation/quic.yaml")
    with pytest.raises(EvaluationDeploymentError, match="adapter.json, adapter.safetensors"):
        deployment._runtime_mounts(plan)
    (adapter / "adapter.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter.safetensors").write_bytes(b"fixture")
    assert deployment._runtime_mounts(plan)[0]["source"] == str(adapter.resolve())
    assert deployment._runtime_mounts(SimpleNamespace(profile="openvla", env_file=str(env_file), experiment=LORA)) == []


@dataclass
class _Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


def test_adapter_mount_is_shared_by_workers_and_static_preflight(tmp_path):
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    (adapter / 'adapter.json').write_text('{}')
    (adapter / 'adapter.safetensors').write_bytes(b'fixture')
    calls = []
    deployment = ComposeDeployment(REPOSITORY,
        environment={'OVLAB_QUIC_ADAPTER_HOST_PATH': str(adapter)},
        runner=lambda command, **kwargs: calls.append(command) or _Result(0))
    plan = deployment.plan('configs/.tests/evaluation/quic.yaml', env_file=ENV_FILE)
    mounts = deployment._runtime_mounts(plan)
    services = deployment.service_spec(plan, mounts)['services']
    for service in services.values():
        assert service['environment']['OVLAB_QUIC_ADAPTER_PATH'] == '/checkpoints/quic-adapter'
        assert any(row.get('target') == '/checkpoints/quic-adapter' and row['read_only']
                   for row in service['volumes'] if isinstance(row, dict))

    checkpoint = SimpleNamespace(host_path=tmp_path, container_path='/checkpoints/resolved/model')
    _PREFLIGHT_CONTRACTS(deployment, plan,
        {'OVLAB_EXPERIMENT_CONFIG': '/opt/ovlab/configs/example.yaml'}, checkpoint, tmp_path)
    command = calls[0]
    assert f'type=bind,source={adapter},target=/checkpoints/quic-adapter,readonly' in command
    assert 'OVLAB_QUIC_ADAPTER_PATH=/checkpoints/quic-adapter' in command
    assert command[command.index('--network') + 1] == 'none'
    assert '--gpus' not in command


class _Runner:
    def __init__(self, *returncodes: int, status_payload: str | None = None) -> None:
        self.returncodes = list(returncodes)
        self.calls: list[dict[str, object]] = []
        self.status_payload = status_payload

    def __call__(self, command, **kwargs):
        self.calls.append({"command": command, **kwargs})
        if command[-4:] == ["ps", "--all", "--format", "json"]:
            profile = command[command.index("--profile") + 1]
            policy = "policy-openvla-oft" if profile == "oft" else "policy-openvla"
            benchmark = "benchmark" if profile == "oft" else "benchmark"
            payload = self.status_payload or "\n".join((
                json.dumps({"Service": policy, "State": "exited", "ExitCode": 0}),
                json.dumps({"Service": benchmark, "State": "exited", "ExitCode": 0}),
            ))
            return _Result(0, stdout=payload)
        result = _Result(self.returncodes.pop(0) if self.returncodes else 0)
        if result.returncode == 0 and "up" in command:
            runs = Path(kwargs["env"]["OVLAB_RUNS_ROOT"])
            (runs / "simulated-run").mkdir(exist_ok=True)
        return result


@pytest.fixture
def deployment_environment(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    runs = tmp_path / "runs"
    runs.mkdir()
    return {
        "PATH": os.environ["PATH"],
        "OVLAB_DATASETS_PATH": str(datasets),
        "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(runs.parent / "exports"),
    }


@pytest.fixture(autouse=True)
def resolved_checkpoint(monkeypatch, tmp_path):
    snapshot = tmp_path / "resolved-checkpoint"
    snapshot.mkdir()
    spec = SimpleNamespace(
        resource_id="openvla-test", repo_id="owner/model", revision="a" * 40,
        expected_sha256="b" * 64,
    )
    checkpoint = SimpleNamespace(
        spec=spec, host_path=snapshot,
        container_path="/checkpoints/resolved/openvla-test", source_kind="test-cache",
        as_dict=lambda: {"checkpoint_id": "openvla-test", "host_path": str(snapshot)},
    )
    monkeypatch.setattr(ComposeDeployment, "_resolve_checkpoint", lambda self, plan: checkpoint)
    monkeypatch.setattr(ComposeDeployment, "_preflight_images", lambda self, plan: None)
    # These tests exercise Compose lifecycle; selected module preparation has
    # separate image/artifact and replay qualification.
    monkeypatch.setattr(ComposeDeployment, "_prepare_metric_execution", lambda self, plan, images, **kwargs: None)
    monkeypatch.setattr(ComposeDeployment, "_prepare_report_execution", lambda self, plan, images: None)
    monkeypatch.setattr(ComposeDeployment, "_preflight_contracts", lambda *args: None)


def test_openvla_egl_run_preflights_starts_and_reaps_one_project(deployment_environment):
    from ovlab_benchctl.gpu_leases import lease_gpus

    runner = _Runner(0, 0, 0)
    deployment_environment["OVLAB_GPU_POOL"] = "2,3"
    deployment = ComposeDeployment(REPOSITORY, environment=deployment_environment, runner=runner)
    plan = deployment.plan(
        LORA,
        profile="openvla",
        renderer="egl",
        env_file=ENV_FILE,
        project_name="ovlab-test-openvla",
    )

    with lease_gpus(deployment_environment) as occupied:
        assert occupied == ("2",)
        result = deployment.run(plan)

    assert result["status"] == result["cleanup"] == "completed"
    assert result["gpu_device"] == "3"
    assert all(call["env"]["OVLAB_GPU_DEVICE"] == "3" for call in runner.calls)
    for service in deployment.service_spec(plan)["services"].values():
        if "gpus" in service:
            assert service["gpus"] == [{"driver": "nvidia", "device_ids": ["${OVLAB_GPU_DEVICE:-0}"]}]
            assert service["environment"]["NVIDIA_VISIBLE_DEVICES"] == "${OVLAB_GPU_DEVICE:-0}"
    assert len(runner.calls) == 5
    config, up, status, down, publish = (call["command"] for call in runner.calls)
    assert config[-2:] == ["config", "--quiet"]
    assert "compose.glfw.yaml" not in " ".join(config)
    assert up[-6:] == [
        "up", "--pull", "never", "--no-build", "--exit-code-from", "benchmark",
    ]
    assert status[-4:] == ["ps", "--all", "--format", "json"]
    assert down[-3:] == ["down", "--volumes", "--remove-orphans"]
    assert publish[-6:] == ["--profile", "reporting", "run", "--rm", "--no-deps", "reporting"]
    assert runner.calls[-1]["env"]["OVLAB_REPORT_RUN_ID"] == "simulated-run"
    assert runner.calls[-1]["env"]["OVLAB_REPORT_ENABLED"] == "true"
    container_experiment = "/opt/ovlab/configs/.tests/evaluation/openvla.yaml"
    assert all(
        call["env"]["OVLAB_EXPERIMENT_CONFIG"] == container_experiment
        for call in runner.calls
    )
    bundle_paths = {call["env"]["OVLAB_CONFIG_BUNDLE_PATH"] for call in runner.calls}
    assert len(bundle_paths) == 1
    assert not Path(next(iter(bundle_paths))).exists()
    assert all(
        call["env"]["OVLAB_CONFIG_BUNDLE_SHA256"]
        == result["config_bundle"]["bundle_sha256"]
        for call in runner.calls
    )
    assert all(call["env"]["OVLAB_RESOLVED_CHECKPOINT_ID"] == "openvla-test" for call in runner.calls)
    assert all(
        call["env"]["OVLAB_RESOLVED_CHECKPOINT_CONTAINER_PATH"]
        == "/checkpoints/resolved/openvla-test"
        for call in runner.calls
    )


def test_success_reports_new_host_run_path(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    datasets = tmp_path / "datasets"
    datasets.mkdir()

    runner = _Runner(0, 0, 0, 0)
    deployment = ComposeDeployment(
        REPOSITORY,
        environment={
            "PATH": os.environ["PATH"],
            "OVLAB_DATASETS_PATH": str(datasets),
            "OVLAB_RUNS_ROOT": str(runs),
            "OVLAB_EXPORTS_ROOT": str(runs.parent / "exports"),
        },
        runner=runner,
    )
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-run-path",
    )

    result = deployment.run(plan)

    assert result["run_path"] == str((runs / "simulated-run").resolve())
    assert result["new_run_paths"] == [str((runs / "simulated-run").resolve())]
    assert result["postprocessing"]["canonical_run_modified"] is False


def test_selected_metric_execution_overrides_only_the_benchmark_image_and_environment(
    deployment_environment, monkeypatch,
):
    execution = {"schema_version": "ovlab.metric-execution/v1", "module_hash": "c" * 64,
        "evaluation": {"image_id": "sha256:" + "d" * 64},
        "recompute": {"image_id": "sha256:" + "e" * 64}}
    monkeypatch.setattr(ComposeDeployment, "_prepare_metric_execution", lambda *args, **kwargs: execution)
    runner = _Runner(0, 0, 0)
    deployment = ComposeDeployment(REPOSITORY, environment=deployment_environment, runner=runner)
    plan = deployment.plan(LORA, env_file=ENV_FILE)
    services = deployment.service_spec(plan)["services"]
    assert "OVLAB_METRIC_EXECUTION" not in services["policy-openvla"]["environment"]
    assert "OVLAB_METRIC_EXECUTION" in services["benchmark"]["environment"]
    result = deployment.run(plan)
    environment = runner.calls[0]["env"]
    assert environment["OVLAB_BENCHMARK_IMAGE"] == execution["evaluation"]["image_id"]
    assert environment["OVLAB_POLICY_IMAGE"] == "ovlab-policy-openvla:local"
    assert environment["OVLAB_MODULE_ARTIFACT_ROOT"] == "/opt/ovlab/module-artifact"
    assert json.loads(environment["OVLAB_METRIC_EXECUTION"]) == execution
    assert result["metric_execution"] == execution


def test_selected_report_execution_is_passed_only_to_postprocessing(deployment_environment, monkeypatch):
    receipt = {"report": {"image_id": "sha256:" + "f" * 64}}
    selected = SimpleNamespace(document=lambda: {"provider": "module:report:fixture/main"})
    monkeypatch.setattr(ComposeDeployment, "_prepare_report_execution", lambda *args: (selected, receipt))
    runner = _Runner(0, 0, 0)
    deployment = ComposeDeployment(REPOSITORY, environment=deployment_environment, runner=runner)
    plan = deployment.plan(LORA, env_file=ENV_FILE)
    result = deployment.run(plan)
    assert result["postprocessing"]["report_config"] == plan.reporting_config
    for call in runner.calls[:-1]:
        assert "OVLAB_REPORT_SELECTION" not in call["env"]
        assert "OVLAB_REPORT_EXECUTION" not in call["env"]
    environment = runner.calls[-1]["env"]
    assert environment["OVLAB_REPORTING_IMAGE"] == receipt["report"]["image_id"]
    assert json.loads(environment["OVLAB_REPORT_EXECUTION"]) == receipt
    assert json.loads(environment["OVLAB_REPORT_SELECTION"]) == selected.document()


def test_reporting_failure_preserves_completed_canonical_run_and_is_not_silent(
    deployment_environment,
):
    runner = _Runner(0, 0, 0, 19)
    deployment = ComposeDeployment(
        REPOSITORY, environment=deployment_environment, runner=runner,
    )
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-reporting-failure",
    )

    with pytest.raises(EvaluationDeploymentError, match="canonical benchmark run completed") as failure:
        deployment.run(plan)

    run_path = Path(deployment_environment["OVLAB_RUNS_ROOT"]) / "simulated-run"
    assert run_path.is_dir()
    assert str(run_path) in str(failure.value)
    assert runner.calls[-2]["command"][-3:] == ["down", "--volumes", "--remove-orphans"]
    assert runner.calls[-1]["command"][-1] == "reporting"


def test_completed_benchmark_without_a_unique_run_refuses_ambiguous_handoff(
    deployment_environment,
):
    class NoArtifactRunner(_Runner):
        def __call__(self, command, **kwargs):
            result = super().__call__(command, **kwargs)
            if result.returncode == 0 and "up" in command:
                (Path(kwargs["env"]["OVLAB_RUNS_ROOT"]) / "simulated-run").rmdir()
            return result

    runner = NoArtifactRunner(0, 0, 0)
    deployment = ComposeDeployment(
        REPOSITORY, environment=deployment_environment, runner=runner,
    )
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-no-run-handoff",
    )

    with pytest.raises(EvaluationDeploymentError, match="exactly one canonical run"):
        deployment.run(plan)

    assert all(call["command"][-1] != "reporting" for call in runner.calls)


def test_oft_glfw_plan_selects_oft_services_and_renderer_overlay():
    deployment = ComposeDeployment(REPOSITORY)
    plan = deployment.plan(
        OFT,
        profile="oft",
        renderer="glfw",
        env_file=ENV_FILE,
        project_name="ovlab-test-oft",
    )

    assert plan.benchmark_service == "benchmark"
    assert deployment.service_spec(plan)["services"][plan.benchmark_service]["environment"]["MUJOCO_GL"] == "glfw"
    assert compose_commands(plan).up_command[-2:] == ("--exit-code-from", "benchmark")
    assert plan.experiment == OFT.removeprefix("configs/")


def test_deployment_defaults_are_read_from_experiment_yaml():
    deployment = ComposeDeployment(REPOSITORY)

    lora = deployment.plan(
        LORA,
        env_file=ENV_FILE,
        project_name="ovlab-test-lora-defaults",
    )
    oft = deployment.plan(
        OFT,
        env_file=ENV_FILE,
        project_name="ovlab-test-oft-defaults",
    )

    assert (lora.profile, lora.renderer) == ("openvla", "")
    assert lora.execution_profile == "plugin://libero/execution/egl.yaml"
    assert (oft.profile, oft.renderer) == ("oft", "")
    assert lora.profile_source == "experiment" and lora.renderer_source == "benchmark"
    assert oft.profile_source == "experiment" and oft.renderer_source == "benchmark"


def test_deploy_target_resolves_bare_experiment_name():
    deployment = ComposeDeployment(REPOSITORY)
    plan = deployment.plan(
        LORA,
        env_file=ENV_FILE,
        project_name="ovlab-test-bare-target",
    )
    assert plan.experiment == LORA.removeprefix("configs/")


def test_quantization_override_is_validated_and_recorded_in_plan():
    deployment = ComposeDeployment(REPOSITORY)
    plan = deployment.plan(
        LORA, quantization="4bit", env_file=ENV_FILE,
        project_name="ovlab-test-quantized",
    )
    assert (plan.quantization, plan.quantization_source) == ("4bit", "cli")
    with pytest.raises(ValueError, match="does not support quantization"):
        deployment.plan(
            "configs/.tests/evaluation/quic.yaml",
            quantization="4bit", env_file=ENV_FILE,
        )
    with pytest.raises(ValueError, match="does not support quantization"):
        deployment.plan(LORA, quantization="invalid", env_file=ENV_FILE)


def test_cli_renderer_override_takes_precedence_over_experiment():
    deployment = ComposeDeployment(REPOSITORY)
    plan = deployment.plan(
        LORA,
        renderer="glfw",
        env_file=ENV_FILE,
        project_name="ovlab-test-renderer-override",
    )

    assert plan.profile == "openvla"
    assert plan.renderer == "glfw"
    assert plan.profile_source == "experiment"
    assert plan.renderer_source == "cli"
    assert deployment.service_spec(plan)["services"][plan.benchmark_service]["environment"]["MUJOCO_GL"] == "glfw"


def test_incompatible_profile_override_is_rejected_before_docker():
    deployment = ComposeDeployment(REPOSITORY)
    with pytest.raises(ValueError, match="incompatible with policy type"):
        deployment.plan(OFT, profile="openvla", env_file=ENV_FILE)


def test_offline_flag_is_part_of_the_deployment_plan():
    deployment = ComposeDeployment(REPOSITORY)
    plan = deployment.plan(
        OFT,
        profile="oft",
        renderer="egl",
        env_file=ENV_FILE,
        project_name="ovlab-test-offline",
        offline=True,
    )

    assert plan.offline is True
    assert plan.document(side_effects_performed=False)["offline"] is True


def test_evaluation_offline_setting_is_resolved_from_yaml(tmp_path):
    repository = tmp_path / "repository"
    shutil.copytree(REPOSITORY / "configs", repository / "configs")
    shutil.copytree(REPOSITORY / "config", repository / "config")
    shutil.copytree(REPOSITORY / "experiments", repository / "experiments")
    copy_projects(repository)
    shutil.copytree(REPOSITORY / "modules", repository / "modules", ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', 'build', 'dist'))
    environment_file = repository / "deploy/compose/.env"
    environment_file.parent.mkdir(parents=True)
    environment_file.write_text("")
    source = repository / LORA
    from ovlab_benchctl.strict_yaml import load, dumps
    document = load(source)
    document["deployment"]["offline"] = True
    source.write_text(dumps(document))
    deployment = ComposeDeployment(repository, environment={})
    plan = deployment.plan(LORA, project_name="offline-from-config")
    assert plan.offline is True
    assert plan.document(side_effects_performed=False)["offline"] is True
    assert deployment.plan(LORA, offline=False).offline is False
    builder = ConfigBundleBuilder(repository)
    bundle = builder.build(LORA, "plugin://libero/execution/egl.yaml")
    from ovlab_benchctl.strict_yaml import load
    with builder.materialize(bundle) as materialized:
        runtime = load(materialized / LORA.removeprefix("configs/"))
        assert "offline" not in runtime["deployment"]
    source_entry = next(item for item in bundle.files if item["path"] == LORA.removeprefix("configs/"))
    assert "source_sha256" in source_entry


def test_stale_policy_and_benchmark_images_fail_before_checkpoint_or_compose(
    deployment_environment,
):
    observed = []

    def inspect(command, **kwargs):
        observed.append((command, kwargs))
        return _Result(0, stdout=json.dumps({"id": "sha256:"+"1"*64, "labels": {IMAGE_CONTRACT_LABEL: "old-contract"}}))

    deployment = ComposeDeployment(
        REPOSITORY, environment=deployment_environment, runner=inspect
    )
    plan = deployment.plan(
        OFT, profile="oft", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-stale-image",
    )

    with pytest.raises(EvaluationDeploymentError, match="images need rebuilding") as failure:
        _PREFLIGHT_IMAGES(deployment, plan)

    assert "bash deploy/scripts/build-images.sh libero/benchmark openvla-oft/policy-openvla-oft reporting" in str(failure.value)
    assert "deployment format mismatch" in str(failure.value)
    assert len(observed) == 3
    assert all(call[0][:3] == ["docker", "image", "inspect"] for call in observed)


def test_openvla_preflight_requires_quantization_capable_policy_image(
    deployment_environment,
):
    def inspect(command, **kwargs):
        del kwargs
        image = command[-1]
        contract = (
            "benchmark-rpc-v2-config-bundle-v5"
            if image == "ovlab-benchmark-libero:local"
            else "canonical-readonly-reporting-v2"
            if image == "ovlab-reporting:local"
            else "resolved-checkpoint-v1"
        )
        return _Result(0, stdout=json.dumps({"id": "sha256:"+"1"*64, "labels": {IMAGE_CONTRACT_LABEL: contract, "io.github.ovlab.role": "libero/benchmark" if image == "ovlab-benchmark-libero:local" else "openvla/policy-openvla", PLUGIN_BUILD_LABEL: plugin_build_identity(REPOSITORY, "benchmark" if image == "ovlab-benchmark-libero:local" else "policy-openvla")}}))

    deployment = ComposeDeployment(
        REPOSITORY, environment=deployment_environment, runner=inspect
    )
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-old-openvla-image",
    )

    with pytest.raises(EvaluationDeploymentError, match="policy-openvla") as failure:
        _PREFLIGHT_IMAGES(deployment, plan)

    assert "build-images.sh openvla/policy-openvla" in str(failure.value)


def test_old_benchmark_worker_requires_only_the_benchmark_rebuild():
    def inspect(command, **kwargs):
        image = command[-1]
        contract = ("resolved-checkpoint-config-bundle-v2" if image == "ovlab-benchmark-libero:local"
                    else "canonical-readonly-reporting-v2" if image == "ovlab-reporting:local"
                    else "policy-rpc-v2-config-bundle-v3")
        return _Result(0, stdout=json.dumps({"id": "sha256:"+"1"*64, "labels": {IMAGE_CONTRACT_LABEL: contract, "io.github.ovlab.role": "libero/benchmark" if image == "ovlab-benchmark-libero:local" else "openvla/policy-openvla", PLUGIN_BUILD_LABEL: plugin_build_identity(REPOSITORY, "benchmark" if image == "ovlab-benchmark-libero:local" else "policy-openvla")}}))
    deployment = ComposeDeployment(REPOSITORY, runner=inspect)
    plan = deployment.plan(LORA, env_file=ENV_FILE)
    with pytest.raises(EvaluationDeploymentError) as failure:
        _PREFLIGHT_IMAGES(deployment, plan)
    assert "build-images.sh libero/benchmark" in str(failure.value)
    assert "build-images.sh libero/benchmark openvla/policy" not in str(failure.value)


def test_preflight_accepts_compatible_images_without_source_tree_lock():
    observed = []
    def inspect(command, **kwargs):
        del kwargs
        observed.append(command)
        image = command[-1]
        contract = (
            "policy-rpc-v2-config-bundle-v3"
            if image == "ovlab-policy-openvla:local"
            else "canonical-readonly-reporting-v2"
            if image == "ovlab-reporting:local"
            else "benchmark-rpc-v2-config-bundle-v5"
        )
        return _Result(0, stdout=json.dumps({"id": "sha256:"+"1"*64, "labels": {IMAGE_CONTRACT_LABEL: contract, "io.github.ovlab.role": "libero/benchmark" if image == "ovlab-benchmark-libero:local" else "openvla/policy-openvla", PLUGIN_BUILD_LABEL: plugin_build_identity(REPOSITORY, "benchmark" if image == "ovlab-benchmark-libero:local" else "policy-openvla")}}))

    deployment = ComposeDeployment(REPOSITORY, runner=inspect)
    plan = deployment.plan(
        LORA, env_file=ENV_FILE, project_name="ovlab-test-stale-source"
    )

    assert _PREFLIGHT_IMAGES(deployment, plan)["openvla/policy-openvla"] == "sha256:" + "1"*64
    assert len(observed) == 3
    assert all("source-manifest" not in " ".join(command) for command in observed)


def test_failed_benchmark_is_cleaned_and_reported(deployment_environment):
    runner = _Runner(0, 17, 0)
    deployment = ComposeDeployment(REPOSITORY, environment=deployment_environment, runner=runner)
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-failure",
    )

    with pytest.raises(EvaluationDeploymentError, match="exit code 17"):
        deployment.run(plan)

    assert runner.calls[-1]["command"][-3:] == ["down", "--volumes", "--remove-orphans"]


def test_policy_failure_is_reported_when_compose_up_returns_zero(deployment_environment):
    statuses = "\n".join((
        json.dumps({"Service": "policy-openvla-oft", "State": "exited", "ExitCode": 6}),
        json.dumps({"Service": "benchmark", "State": "exited", "ExitCode": 0}),
    ))
    runner = _Runner(0, 0, 0, status_payload=statuses)
    deployment = ComposeDeployment(REPOSITORY, environment=deployment_environment, runner=runner)
    plan = deployment.plan(
        OFT, profile="oft", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-policy-failure",
    )

    with pytest.raises(EvaluationDeploymentError, match="policy-openvla-oft exited with code 6"):
        deployment.run(plan)

    assert runner.calls[-1]["command"][-3:] == ["down", "--volumes", "--remove-orphans"]


def test_failed_compose_preflight_never_starts_services(deployment_environment):
    runner = _Runner(2)
    deployment = ComposeDeployment(REPOSITORY, environment=deployment_environment, runner=runner)
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-config-failure",
    )

    with pytest.raises(EvaluationDeploymentError, match="configuration failed"):
        deployment.run(plan)

    assert len(runner.calls) == 1


def test_evaluation_does_not_require_unused_dataset_mount(tmp_path):
    datasets = tmp_path / "missing-datasets"
    runs = tmp_path / "runs"
    runs.mkdir()
    runner = _Runner()
    deployment = ComposeDeployment(REPOSITORY, environment={
        "OVLAB_DATASETS_PATH": str(datasets),
        "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(runs.parent / "exports"),
    }, runner=runner)
    plan = deployment.plan(
        OFT, profile="oft", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-missing-cache",
    )

    assert deployment.run(plan)["status"] == "completed"
    assert not datasets.exists()
    assert not any(isinstance(mount, dict) and mount.get("target") == "/datasets"
                   for mount in deployment.service_spec(plan)["services"]["benchmark"]["volumes"])


def test_evaluation_does_not_create_unrequested_datasets(tmp_path):
    runs = tmp_path / "ovlab-data/runs"
    runs.mkdir(parents=True)
    runner = _Runner(0, 0, 0)
    deployment = ComposeDeployment(REPOSITORY, environment={
        "PATH": os.environ["PATH"],
        "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(runs.parent / "exports"),
    }, runner=runner)
    plan = deployment.plan(
        OFT, profile="oft", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-managed-datasets",
    )

    result = deployment.run(plan)

    datasets = tmp_path / "ovlab-data/datasets/libero"
    assert not datasets.exists()
    assert result["datasets_root"] is None


def test_missing_runs_root_is_created_setgid_without_world_access(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    runs = tmp_path / "data/runs"
    runner = _Runner(0, 0, 0)
    deployment = ComposeDeployment(REPOSITORY, environment={
        "OVLAB_DATASETS_PATH": str(datasets),
        "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(runs.parent / "exports"),
    }, runner=runner)
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-create-runs",
    )

    deployment.run(plan)

    assert runs.is_dir()
    assert runs.stat().st_mode & 0o7777 == 0o2770
    assert all(call["env"]["OVLAB_HOST_ARTIFACT_GID"] == str(os.getgid()) for call in runner.calls)


def test_experiment_scope_preflights_nested_run_and_export_directories(tmp_path):
    from ovlab_core.experiment_scope import ExperimentScope

    runs = tmp_path / "runs"
    runs.mkdir()
    exports = tmp_path / "exports"
    deployment = ComposeDeployment(REPOSITORY, environment={
        "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(exports),
        "OVLAB_EXPERIMENT_ID": "comparison_2026-11-06_1234",
        "OVLAB_EXPERIMENT_NODE": "model-a/task-1/ablation-b",
    })
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-experiment-scope",
    )

    deployment._preflight_bind_sources(plan)
    scope = ExperimentScope.from_environment(deployment.environment)
    assert scope is not None
    scoped_runs = scope.runs_root(runs, "evaluate")
    assert scoped_runs.is_dir()
    for category in ("train", "evaluate"):
        for kind in ("grouped", "isolated", "interactive"):
            assert (scope.exports_root(exports, category) / kind).is_dir()
    assert not (exports / "evaluate" / "derived").exists()
    assert all(
        directory.stat().st_mode & 0o7777 == 0o2770
        for directory in (runs / scope.experiment_id, scoped_runs, exports / scope.experiment_id)
    )
    run = scoped_runs / "run-1"
    run.mkdir()
    assert deployment._run_directories(runs, scope) == {run.resolve()}


def test_scoped_compose_run_publishes_exact_nested_canonical_path(tmp_path):
    class ScopedRunner(_Runner):
        def __call__(self, command, **kwargs):
            if "up" in command:
                self.calls.append({"command": command, **kwargs})
                scope = kwargs["env"]["OVLAB_EXPERIMENT_ID"]
                node = kwargs["env"]["OVLAB_EXPERIMENT_NODE"]
                runs = Path(kwargs["env"]["OVLAB_RUNS_ROOT"])
                (runs / scope / "evaluate" / node / "simulated-run").mkdir(parents=True)
                return _Result(self.returncodes.pop(0) if self.returncodes else 0)
            return super().__call__(command, **kwargs)

    datasets = tmp_path / "datasets"
    datasets.mkdir()
    runs = tmp_path / "runs"
    runs.mkdir()
    exports = tmp_path / "exports"
    runner = ScopedRunner(0, 0, 0)
    deployment = ComposeDeployment(REPOSITORY, environment={
        "PATH": os.environ["PATH"],
        "OVLAB_DATASETS_PATH": str(datasets),
        "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(exports),
        "OVLAB_EXPERIMENT_ID": "study-1",
        "OVLAB_EXPERIMENT_NODE": "model-a/task-1",
    }, runner=runner)
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-scoped-run",
    )
    result = deployment.run(plan)

    expected = runs / "study-1/evaluate/model-a/task-1/simulated-run"
    assert result["run_path"] == str(expected.resolve())
    assert all(
        call["env"]["OVLAB_EVALUATION_OUTPUT_ROOT"] == "/var/lib/ovlab/runs/study-1/evaluate/model-a/task-1"
        for call in runner.calls
    )
    assert runner.calls[-1]["env"]["OVLAB_EXPERIMENT_NODE"] == "model-a/task-1"


def test_dry_run_has_no_docker_side_effects(monkeypatch):
    from collections import Counter
    from ovlab_benchctl.source_checks import PinnedCheckout

    counts = Counter()
    check = PinnedCheckout._check

    def counted(self):
        counts[self] += 1
        check(self)

    monkeypatch.setattr(PinnedCheckout, "_check", counted)
    runner = _Runner()
    deployment = EvaluationDeployment(REPOSITORY, runner=runner)
    plan = deployment.plan(
        LORA, profile="openvla", renderer="egl", env_file=ENV_FILE,
        project_name="ovlab-test-plan",
    )
    assert all(n == 2 for n in counts.values())
    counts.clear()
    result = deployment.run(plan, dry_run=True)
    assert all(n == 2 for n in counts.values())

    assert result["deployment"] == "docker-compose"
    assert result["side_effects_performed"] is False
    assert result["config_bundle"]["read_only"] is True
    assert result["config_bundle"]["file_count"] > 1
    assert runner.calls == []


def test_config_bundle_is_minimal_deterministic_and_read_only(tmp_path):
    builder = ConfigBundleBuilder(REPOSITORY)
    first = builder.build(LORA, "plugin://libero/execution/egl.yaml")
    second = builder.build(LORA, "plugin://libero/execution/egl.yaml")

    assert first == second
    paths = {item["path"] for item in first.files}
    assert ".tests/evaluation/openvla.yaml" in paths
    assert ".tests/components/openvla-benchmark.yaml" in paths
    assert ".tests/components/openvla-protocol.yaml" in paths
    assert "plugins/configs/openvla/policy/lora.yaml" in paths
    assert "plugins/configs/libero/interfaces/osc-pose-v1.yaml" in paths
    assert "plugins/configs/openvla/registry/default.yaml" in paths
    assert "plugins/configs/libero/execution/egl.yaml" in paths
    assert "configs/.tests/evaluation/oft.yaml" not in paths

    with builder.materialize(first) as root:
        manifest = root / ".ovlab-bundle.json"
        assert manifest.is_file()
        assert json.loads(manifest.read_text(encoding="utf-8"))["bundle_sha256"] == first.sha256
        assert all((root / path).stat().st_mode & 0o222 == 0 for path in paths)
        materialized = root
    assert not materialized.exists()


def test_quantization_override_changes_materialized_policy_and_bundle_identity(tmp_path):
    import hashlib

    builder = ConfigBundleBuilder(REPOSITORY)
    original = builder.build(LORA, "plugin://libero/execution/egl.yaml")
    quantized = builder.build(LORA, "plugin://libero/execution/egl.yaml", quantization="4bit")
    assert quantized.sha256 != original.sha256
    assert quantized.summary()["quantization_override"] == "4bit"
    assert quantized.document()["quantization_override"] == "4bit"

    with builder.materialize(quantized) as root:
        for item in quantized.files:
            content = (root / item["path"]).read_bytes()
            assert len(content) == item["size"]
            assert hashlib.sha256(content).hexdigest() == item["sha256"]
        copied = tmp_path / "overridden"
        shutil.copytree(root, copied / "configs")
        policy = ConfigBundleBuilder(copied).load_component(
            "plugin://openvla/policy/lora.yaml", "policy",
        )
        assert policy["settings"]["runtime"]["quantization"] == "4bit"

    assert builder.load_component("plugin://openvla/policy/lora.yaml", "policy")["settings"]["runtime"]["quantization"] == "none"


def test_config_bundle_identity_changes_when_selected_yaml_changes(tmp_path):
    copied = tmp_path / "repository"
    copied.mkdir()
    source = REPOSITORY / "configs"
    destination = copied / "configs"
    shutil.copytree(source, destination)
    shutil.copytree(REPOSITORY / "config", copied / "config")
    shutil.copytree(REPOSITORY / "experiments", copied / "experiments")
    copy_projects(copied)
    shutil.copytree(REPOSITORY / "modules", copied / "modules", ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', 'build', 'dist'))
    builder = ConfigBundleBuilder(copied)
    before = builder.build(LORA, "plugin://libero/execution/egl.yaml")
    experiment = copied / "configs/.tests/evaluation/openvla.yaml"
    experiment.write_text(
        experiment.read_text(encoding="utf-8").replace(
            "evaluation smoke", "evaluation smoke changed"
        ),
        encoding="utf-8",
    )
    after = builder.build(LORA, "plugin://libero/execution/egl.yaml")
    assert before.sha256 != after.sha256


def test_deployment_rejects_non_experiment_configuration():
    deployment = ComposeDeployment(REPOSITORY)
    with pytest.raises(ValueError, match="kind"):
        deployment.plan(
            "plugin://openvla/policy/default.yaml",
            profile="openvla",
            renderer="egl",
            env_file=ENV_FILE,
        )


def test_public_cli_exposes_compose_dry_run_without_invoking_docker():
    completed = subprocess.run(
        [
            str(OVLAB), "eval", "run", LORA,
            "--renderer", "egl", "--project-name", "ovlab-cli-test",
            "--offline", "--dry-run", "--json",
        ],
        cwd=REPOSITORY,
        env={**os.environ, "OVLAB_COMPOSE_ENV_FILE": ENV_FILE},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 0 and completed.stderr == "", completed.stdout
    payload = json.loads(completed.stdout)
    assert payload["command"] == "eval run"
    assert payload["result"]["profile"] == "openvla"
    assert payload["result"]["offline"] is True
    assert payload["result"]["side_effects_performed"] is False


def test_public_cli_quantization_override_changes_dry_run_bundle():
    common = [str(OVLAB), "eval", "run", LORA, "--dry-run", "--json"]
    environment = {**os.environ, "OVLAB_COMPOSE_ENV_FILE": ENV_FILE}
    normal = subprocess.run(
        common, cwd=REPOSITORY, env=environment, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    forced = subprocess.run(
        [*common, "--quantization", "4bit"], cwd=REPOSITORY, env=environment,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    assert normal.returncode == forced.returncode == 0
    baseline = json.loads(normal.stdout)["result"]
    override = json.loads(forced.stdout)["result"]
    assert (baseline["quantization"], baseline["quantization_source"]) == ("none", "policy")
    assert (override["quantization"], override["quantization_source"]) == ("4bit", "cli")
    assert override["config_bundle"]["quantization_override"] == "4bit"
    assert override["config_bundle"]["bundle_sha256"] != baseline["config_bundle"]["bundle_sha256"]


def test_public_cli_reads_profile_and_renderer_from_experiment():
    completed = subprocess.run(
        [
            str(OVLAB), "eval", "run", OFT,
            "--project-name", "ovlab-cli-yaml-defaults",
            "--offline", "--dry-run", "--json",
        ],
        cwd=REPOSITORY,
        env={**os.environ, "OVLAB_COMPOSE_ENV_FILE": ENV_FILE},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 0 and completed.stderr == ""
    result = json.loads(completed.stdout)["result"]
    assert result["profile"] == "oft"
    assert result["renderer"] == ""
    assert result["execution_profile"] == "plugin://libero/execution/egl.yaml"
    assert result["profile_source"] == "experiment"
    assert result["renderer_source"] == "benchmark"


def test_deploy_dry_run_needs_only_system_python_and_standard_library():
    completed = subprocess.run(
        [
            "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "HOME=/tmp",
            f"OVLAB_ROOT={REPOSITORY}", f"OVLAB_COMPOSE_ENV_FILE={ENV_FILE}",
            str(OVLAB), "eval", "run", LORA,
            "--project-name", "ovlab-stdlib-test",
            "--dry-run", "--json",
        ],
        cwd=REPOSITORY,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 0 and completed.stderr == ""
    assert json.loads(completed.stdout)["result"]["deployment"] == "docker-compose"


def test_experiment_bundle_rejects_inheritance_outside_experiments(tmp_path):
    repository = tmp_path / "repository"
    (repository / "configs").mkdir(parents=True)
    evaluation = repository / "experiments" / "evaluation"
    evaluation.mkdir(parents=True)
    (evaluation / "escape.yaml").write_text(
        'kind: experiment\nextends: ../../configs/parent.yaml\n', encoding="utf-8"
    )
    (repository / "configs" / "parent.yaml").write_text(
        'kind: experiment\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="extends escapes"):
        ConfigBundleBuilder(repository).load_component(
            "experiments/evaluation/escape.yaml", "experiment"
        )


def test_policy_requirements_cannot_override_offline_or_provenance_controls(monkeypatch):
    from ovlab_execution_sdk import RuntimeRequirements
    import ovlab_benchctl.execution_bindings as bindings
    monkeypatch.setattr(bindings, 'policy_requirements', lambda *args, **kwargs:
                        RuntimeRequirements(environment={'HF_HUB_OFFLINE': '0'}))
    deployment = ComposeDeployment(REPOSITORY, environment={})
    plan = deployment.plan(LORA, env_file=ENV_FILE)
    with pytest.raises(EvaluationDeploymentError, match='policy environment overlaps'):
        deployment.service_spec(plan)


def test_policy_requirements_see_selected_cli_quantization(monkeypatch):
    import ovlab_benchctl.execution_bindings as bindings
    original = bindings.policy_requirements
    observed = []
    def requirements(plugin, document, *args, **kwargs):
        observed.append(document['settings']['runtime']['quantization'])
        return original(plugin, document, *args, **kwargs)
    monkeypatch.setattr(bindings, 'policy_requirements', requirements)
    deployment = ComposeDeployment(REPOSITORY, environment={})
    plan = deployment.plan(LORA, env_file=ENV_FILE, quantization='8bit')
    deployment.service_spec(plan)
    assert observed == ['8bit']

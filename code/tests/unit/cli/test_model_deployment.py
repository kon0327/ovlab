"""Policy-only deployment lifecycle and the public train/eval/deploy contract."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from ovlab_benchctl.cli_commands import shared
from ovlab_benchctl.command_parser import build_parser, dispatch
from ovlab_benchctl.application import OvlabApplication
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.config_paths import resolve_config_path
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigSchemaError
from ovlab_benchctl.image_metadata import IMAGE_CONTRACT_LABEL
from ovlab_benchctl.plugin_identity import PLUGIN_BUILD_LABEL, plugin_build_identity
from ovlab_benchctl.model_deployment import ModelDeployment, resolve_policy_service
from ovlab_benchctl.playground_models import PlaygroundModels
from ovlab_benchctl.playground_runtime import playground_deployment, stop
from ovlab_benchctl.strict_yaml import load

ROOT = Path(__file__).resolve().parents[4]


class Docker:
    def __init__(self):
        self.commands = []
        self.created = False
        self.running = True
        self.plan = None
        self.labels = {}

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        value = ""
        if command[:3] == ["docker", "container", "inspect"]:
            if not self.created:
                return SimpleNamespace(returncode=1, stdout="", stderr="Error: No such container")
            plan = self.plan
            value = json.dumps([{
                "Id": "container-1", "Image": "image-1",
                "Config": {"Labels": self.labels},
                "State": {"Running": self.running, "Health": {"Status": "healthy"}},
                "HostConfig": {"PortBindings": {f"{plan.container_port}/tcp": [{"HostIp": plan.host, "HostPort": str(plan.port)}]}},
            }])
        elif command[:3] == ["docker", "image", "inspect"]:
            value = json.dumps([{"Id": "image-1", "Config": {"Labels": {
                IMAGE_CONTRACT_LABEL: "policy-rpc-v2-config-bundle-v3",
                "io.github.ovlab.service.transport": "tcp-persistent-v1",
                "io.github.ovlab.role": self.plan.role,
                PLUGIN_BUILD_LABEL: plugin_build_identity(ROOT, self.plan.role)}}}])
        elif command[:2] == ["docker", "run"]:
            self.labels = dict(command[i + 1].split("=", 1) for i, flag in enumerate(command) if flag == "--label")
            self.created = True
            value = "container-1"
        elif command[:3] == ["docker", "container", "rm"]:
            self.created = False
        elif command[:2] == ["docker", "exec"]:
            value = '{"ready":true}'
        return SimpleNamespace(returncode=0, stdout=value, stderr="")


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    docker = Docker()
    owner = ModelDeployment(ROOT, environment={"OVLAB_MODEL_DATA_ROOT": str(tmp_path / "data")}, runner=docker)
    spec = SimpleNamespace(resource_id="model", revision="a" * 40, expected_sha256="b" * 64)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.setattr(owner, "_checkpoint", lambda plan: SimpleNamespace(
        spec=spec, host_path=checkpoint, as_dict=lambda: {"resource_id": "model"}))
    return owner, docker


def test_model_deployment_builds_only_policy_and_retains_a_verified_service(deployment):
    owner, docker = deployment
    plan = owner.plan("configs/.tests/deploy/openvla.yaml", quantization="4bit", port=8123)
    docker.plan = plan
    result = owner.run(plan)
    assert result["status"] == "ready"
    builds = [command for command in docker.commands if command[0] == "bash"]
    assert len(builds) == 1 and builds[0][-1] == "openvla/policy-openvla"
    command = next(command for command in docker.commands if command[:2] == ["docker", "run"])
    assert "127.0.0.1:8123:8000" in command
    assert command[-1] == "--persistent"
    assert not any("benchmark" in arg or arg == "reporting" for arg in command)
    assert docker.created
    assert owner.inspect("test-openvla")["state"]["Running"]
    assert owner.verify("test-openvla")["verified"] is True
    preview = owner.stop("test-openvla", dry_run=True)
    assert preview["side_effects_performed"] is False and docker.created
    assert owner.stop("test-openvla")["status"] == "stopped" and not docker.created


def test_model_deployment_dry_run_has_no_docker_or_disk_side_effects(deployment):
    owner, docker = deployment
    plan = owner.plan("configs/.tests/deploy/openvla.yaml", quantization="8bit")
    result = owner.run(plan, dry_run=True)
    assert result["quantization"] == "8bit"
    assert result["side_effects_performed"] is False
    assert not docker.commands and not owner.state_root.exists()
    offline = owner.run(owner.plan("configs/.tests/deploy/openvla.yaml", offline=True), dry_run=True)
    assert offline["build_command"][-2:] == ["openvla/policy-openvla", "--offline"]


def test_playground_deploys_registered_yaml_and_reuses_only_verified_settings(deployment):
    owner, docker = deployment
    owner.managed_by = playground_deployment(ROOT, environment=owner.environment).managed_by
    launcher = PlaygroundModels(ROOT, ["openvla-oft"], offline=True)
    launcher.owner = owner
    row = launcher.catalog()[0]
    assert row["repo"] == "moojink/openvla-7b-oft-finetuned-libero-10"
    message = dict(target=row["target"], port=8123, quantization="4bit", download=False, build=False)
    for bad in (dict(target="../../private.yaml"), dict(port=True), dict(quantization="1bit"), dict(download=True)):
        with pytest.raises(ValueError):
            launcher.launch({**message, **bad})
    assert not docker.commands
    docker.plan = owner.plan(row["target"], port=8123, quantization="4bit", offline=True)
    assert launcher.launch(message) == (8123, "openvla-oft")
    command = next(cmd for cmd in docker.commands if cmd[:2] == ["docker", "run"])
    target = command[command.index("serve") + 1]
    assert (Path(docker.plan.state_directory) / target.removeprefix("/opt/ovlab/")).is_file()
    policy_path = Path(docker.plan.state_directory) / "configs/plugins/configs/openvla-oft/policy/default.yaml"
    settings = load(policy_path)["settings"]
    assert settings["input"]["shape"] == [256, 256, 3]
    assert settings["runtime"]["quantization"] == "4bit"
    assert not any(cmd[0] == "bash" for cmd in docker.commands)
    assert launcher.launch(message) == (8123, "openvla-oft")
    assert sum(cmd[:2] == ["docker", "run"] for cmd in docker.commands) == 1
    with pytest.raises(ValueError, match="different settings"):
        launcher.launch({**message, "quantization": "8bit"})
    assert docker.created
    assert stop(owner) == {"sessions": 0, "models": ["openvla-oft"]}
    assert not docker.created
    assert stop(owner) == {"sessions": 0, "models": []}


def test_playground_stop_preserves_external_services_and_replacements(deployment):
    owner, docker = deployment
    plan = owner.plan("configs/.tests/deploy/openvla.yaml")
    docker.plan = plan
    owner.run(plan)
    playground = playground_deployment(ROOT, environment=owner.environment, runner=docker)
    assert stop(playground)["models"] == [] and docker.created
    owner.stop(plan.target)
    owner.managed_by = playground.managed_by
    owner.run(plan)
    docker.labels["ovlab.owner"] = "another-playground"
    with pytest.raises(RuntimeError, match="another owner"):
        stop(playground)
    assert docker.created


def test_playground_shutdown_aborts_pending_model_startup(deployment):
    owner, docker = deployment
    launcher = PlaygroundModels(ROOT, ["openvla"])
    docker.plan = owner.plan("configs/.tests/deploy/openvla.yaml")

    def progress(message):
        if docker.created:
            launcher.closing = True
        launcher._progress(message)

    owner.progress = progress
    with pytest.raises(RuntimeError, match="Playground is closing"):
        owner.run(docker.plan)
    assert not docker.created


def test_deployment_rejects_existing_container_and_cleans_failed_start(deployment):
    owner, docker = deployment
    plan = owner.plan("configs/.tests/deploy/openvla.yaml")
    docker.plan = plan
    docker.created = True
    with pytest.raises(ConfigCompatibilityError, match="already exists"):
        owner.run(plan)
    docker.created = False
    docker.running = False
    with pytest.raises(RuntimeError, match="did not become ready"):
        owner.run(plan)
    assert not docker.created
    assert json.loads((Path(plan.state_directory) / "deployment.json").read_text())["status"] == "failed"


def test_deployment_verify_detects_modified_bundle(deployment):
    owner, docker = deployment
    plan = owner.plan("configs/.tests/deploy/openvla.yaml")
    docker.plan = plan
    owner.run(plan)
    path = Path(plan.state_directory) / "configs/plugins/configs/openvla/policy/lora.yaml"
    path.chmod(0o644)
    path.write_text(path.read_text() + "\n# modified\n")
    with pytest.raises(ConfigCompatibilityError, match="config file changed"):
        owner.verify("test-openvla")


def test_deployment_cli_override_reaches_service_settings_without_benchmark(tmp_path, monkeypatch):
    builder = ConfigBundleBuilder(ROOT)
    bundle = builder.build("configs/.tests/deploy/openvla.yaml", None, quantization="4bit", kind="deployment")
    repo = tmp_path / "repository"
    with builder.materialize(bundle) as root:
        shutil.copytree(root, repo / "configs")
    local = tmp_path / "machine.yaml"
    local.write_text((ROOT / "config/local/example.yaml").read_text())
    app = OvlabApplication(repo, environment={"OVLAB_LOCAL_PROFILE": str(local)})
    monkeypatch.setattr(app.resolver, "_benchmark", lambda *args: pytest.fail("deployment constructed a benchmark"))
    resolved = resolve_policy_service(app, repo / "configs/.tests/deploy/openvla.yaml")
    assert resolved.policy_settings.quantization.value == "4bit"
    assert builder.load_component("plugin://openvla/policy/lora.yaml", "policy")["settings"]["runtime"]["quantization"] == "none"
    assert not any(item["path"].startswith(("benchmarks/", "protocols/", "metrics/")) for item in bundle.files)


@pytest.mark.parametrize("domain", ("train", "eval", "deploy"))
def test_domains_share_run_inspect_verify_target_and_dry_run(domain):
    parser = build_parser()
    for operation in ("run", "inspect", "verify"):
        args = parser.parse_args([domain, operation, "example"])
        assert args.target == "example"
    assert parser.parse_args([domain, "run", "example", "--dry-run"]).dry_run


def test_train_dry_run_uses_planner_without_starting_trainer(monkeypatch):
    app = SimpleNamespace(train_plan=lambda target, **kwargs: {"target": target, "model_initialized": False})
    monkeypatch.setattr(shared, "application", lambda: app)
    result, _, _ = dispatch(build_parser().parse_args(["train", "run", "openvla-full-reference", "--dry-run"]))
    assert result["side_effects_performed"] is False


def test_explicit_plugin_paths_cover_model_deployment_and_training():
    assert resolve_config_path("plugin://openvla/deploy/default.yaml", ROOT, "deploy").is_file()
    assert resolve_config_path("plugin://openvla-quic/train/default.yaml", ROOT, "experiments/training").is_file()
    assert not (ROOT / "configs/training").exists()


def test_connection_endpoint_verifies_identity_and_uses_published_port(deployment):
    owner, docker = deployment
    plan = owner.plan("configs/.tests/deploy/openvla.yaml", port=8123)
    docker.plan = plan
    owner.run(plan)
    assert owner.connection_endpoint("test-openvla") == {"host": "127.0.0.1", "port": 8123}
    docker.running = False
    with pytest.raises(ConfigCompatibilityError, match="not running"):
        owner.connection_endpoint("test-openvla")

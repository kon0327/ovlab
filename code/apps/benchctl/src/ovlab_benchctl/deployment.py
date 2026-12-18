"""Dependency-light Docker Compose orchestration for the public OVLAB CLI."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from ovlab_core.progress import draw_progress_line, fit_progress_line
from ovlab_core.experiment_scope import ExperimentScope

from .source_checks import planning_sources, preview_sources
from .policy_plugins import with_registry

from .schema import validate
from .strict_yaml import load
from .config_bundle import ConfigBundleBuilder
from .errors import ConfigSchemaError
from .image_metadata import IMAGE_CONTRACT_LABEL
from .wandb_tracking import track_run


class ComposeDeploymentError(RuntimeError):
    """A Docker Compose deployment failed or could not be cleaned up."""


class _ComposeProgressOutput:
    """Redraw benchmark progress after Compose has converted container output to lines."""

    def __init__(self, stream, benchmark_service: str) -> None:
        self.stream = stream
        self.benchmark_service = benchmark_service
        self.interactive = bool(getattr(stream, "isatty", lambda: False)())
        self.active = False

    def write(self, line: str) -> None:
        if self.interactive and " | " in line:
            service, message = line.split(" | ", 1)
            service = re.sub(r"\x1b\[[0-9;]*m", "", service).strip()
            if service.startswith(self.benchmark_service + "-") and message.startswith("[Evaluation]"):
                value = message.rstrip("\r\n")
                final = any(f" {status}" in value for status in ("completed", "failed", "aborted"))
                value = fit_progress_line(value, shutil.get_terminal_size((80, 24)).columns)
                draw_progress_line(self.stream, value, final=final)
                self.active = not final
                return
        if self.active:
            self.stream.write("\r\x1b[2K\n")
            self.active = False
        self.stream.write(line)
        self.stream.flush()

    def close(self) -> None:
        if self.active:
            self.stream.write("\n")
            self.stream.flush()
            self.active = False


@dataclass(frozen=True)
class ComposeDeploymentPlan:
    experiment: str
    profile: str
    renderer: str
    profile_source: str
    renderer_source: str
    quantization: str
    quantization_source: str
    project_name: str
    env_file: str
    local_profile: str | None
    offline: bool
    benchmark_service: str
    reporting_enabled: bool
    reporting_config: str
    compose_files: tuple[str, ...]
    config_command: tuple[str, ...]
    up_command: tuple[str, ...]
    status_command: tuple[str, ...]
    down_command: tuple[str, ...]
    postprocess_command: tuple[str, ...]
    plugin_type: str = ""
    benchmark_provider: str = ""
    policy_provider: str = ""
    execution_profile: str | None = None
    execution_profile_source: str = "benchmark"
    execution: dict = field(default_factory=dict)
    backend: str = "compose"

    def document(self, *, side_effects_performed: bool) -> dict[str, object]:
        return {
            "deployment": "docker-compose" if self.backend == "compose" else "engines",
            "plugin_type": self.plugin_type,
            "policy_provider": self.policy_provider,
            "benchmark_provider": self.benchmark_provider,
            "execution_profile": self.execution_profile,
            "execution_profile_source": self.execution_profile_source,
            "experiment": self.experiment,
            "profile": self.profile,
            "renderer": self.renderer,
            "profile_source": self.profile_source,
            "renderer_source": self.renderer_source,
            "quantization": self.quantization,
            "quantization_source": self.quantization_source,
            "project_name": self.project_name,
            "env_file": self.env_file,
            "local_profile": self.local_profile,
            "offline": self.offline,
            "benchmark_service": self.benchmark_service,
            "reporting_enabled": self.reporting_enabled,
            "reporting_config": self.reporting_config,
            "compose_files": list(self.compose_files),
            "config_command": list(self.config_command),
            "up_command": list(self.up_command),
            "status_command": list(self.status_command),
            "down_command": list(self.down_command),
            "postprocess_command": list(self.postprocess_command),
            "side_effects_performed": side_effects_performed,
            **({"execution": self.execution} if self.execution else {}),
        }


class ComposeDeployment:
    """Start and reap one isolated benchmark/policy Compose project."""

    _IMAGE_CONTRACT_LABEL = IMAGE_CONTRACT_LABEL
    _POLICY_CONTRACT = "policy-rpc-v2-config-bundle-v3"

    @with_registry
    def _plugin(self, plan):
        from .policy_plugins import plugin_for_type, plugin_for_profile
        return plugin_for_type(plan.plugin_type, self.repository_root, provider=getattr(plan, "policy_provider", None) or None) if getattr(plan, "plugin_type", "") else plugin_for_profile(plan.profile, self.repository_root)

    def _benchmark_document(self, plan):
        builder = ConfigBundleBuilder(self.repository_root)
        document = builder.load_component(plan.experiment, "experiment")
        return builder.load_component(document["components"]["benchmark"], "benchmark")

    def _benchmark(self, plan):
        from .benchmark_plugins import benchmark_for_document
        return benchmark_for_document(self._benchmark_document(plan), self.repository_root)

    def _benchmark_runtime(self, plan):
        builder = ConfigBundleBuilder(self.repository_root)
        experiment = builder.load_component(plan.experiment, "experiment")
        owner = self._benchmark(plan)
        profiles = owner.descriptor.get("execution_profiles", {})
        if not plan.execution_profile and plan.renderer and plan.renderer not in profiles:
            raise ComposeDeploymentError(f"benchmark does not support execution profile {plan.renderer!r}")
        reference = plan.execution_profile or profiles.get(plan.renderer) or owner.descriptor.get("default_execution_profile")
        profile = builder.load_component(reference, "execution_profile") if reference else {}
        if profile and profile.get("provider") != str(owner.ref):
            raise ComposeDeploymentError("execution profile belongs to a different benchmark provider")
        local = load(plan.local_profile) if plan.local_profile else {}
        from .execution_bindings import benchmark_requirements
        runtime, needs = benchmark_requirements(owner, self._benchmark_document(plan),
            execution_profile=profile, local_execution=local.get("execution", {}),
            devices=local.get("devices", {"primary_gpu": "cuda:0"}), environment=self.environment,
            deployment=experiment.get("deployment", {}))
        from ovlab_benchmarks import BenchmarkDeploymentSpec, BenchmarkRuntimeMount
        runtime = BenchmarkDeploymentSpec(runtime.build_role, runtime.image, runtime.image_env, needs.gpu,
            needs.environment, tuple(BenchmarkRuntimeMount(m.source, m.target, m.read_only, m.required_files) for m in needs.mounts))
        declared = owner.descriptor["deployment"]
        role = runtime.build_role if "/" in runtime.build_role else f"{owner.ref.project}/{runtime.build_role}"
        if (role, runtime.image, runtime.image_env) != (declared["role"], declared["image"], declared["image_env"]):
            raise ComposeDeploymentError("benchmark deployment hook differs from its registered build/image")
        return runtime, needs

    def _benchmark_control(self, plan):
        return self._benchmark_runtime(plan)[0]

    def _execution_binding(self, plan):
        return getattr(plan, 'execution', {}).get('policy', {'engine': 'docker'})

    def _managed_policy(self, plan):
        return self._execution_binding(plan)['engine'] == 'docker'

    @contextmanager
    def _gpu_lease(self, plan, policy_needs, benchmark_needs, *, count=1):
        from .gpu_leases import lease_gpus

        managed_policy = self._execution_binding(plan)["engine"] != "external"
        if not (benchmark_needs.gpu or (managed_policy and policy_needs.gpu)):
            yield None
            return
        environment = dict(self.environment)
        if environment.get("SLURM_JOB_ID"):
            if plan.backend == "compose":
                raise ComposeDeploymentError("GPU execution inside Slurm requires the Apptainer engine")
        else:
            for key in ("OVLAB_GPU_POOL", "OVLAB_GPU_DEVICE"):
                if (value := self._environment_value(plan, key)) is not None:
                    environment[key] = value
        data_root = self._bind_source(plan, "OVLAB_DATA_ROOT") or self._bind_source(plan, "OVLAB_RUNS_ROOT").parent
        environment["OVLAB_DATA_ROOT"] = str(data_root)
        with lease_gpus(environment, count=count) as selected:
            yield ",".join(selected)

    def _profile_images(self, plan):
        deploy = self._plugin(plan).descriptor["deployment"]
        benchmark = self._benchmark(plan).descriptor["deployment"]
        images = [(benchmark["image_env"], benchmark["image"], benchmark["role"])]
        if self._managed_policy(plan):
            images.append((deploy["image_env"], deploy["image"], deploy["role"]))
        images.append(("OVLAB_REPORTING_IMAGE", "ovlab-reporting:local", "reporting"))
        return tuple(images)

    def _image_contract(self, role):
        from .policy_plugins import registry_document
        benchmark_roles = {item["deployment"]["role"] for item in registry_document(self.repository_root).get("benchmarks", {}).values() if "deployment" in item}
        if role in benchmark_roles:
            return "benchmark-rpc-v2-config-bundle-v5"
        return {"reporting": "canonical-readonly-reporting-v2"}.get(role, self._POLICY_CONTRACT)

    def _policy_document(self, plan):
        builder = ConfigBundleBuilder(self.repository_root)
        experiment = builder.load_component(plan.experiment.removeprefix("configs/"), "experiment")
        policy = builder.load_component(experiment["components"]["policy"], "policy")
        if getattr(plan, "quantization", None) is not None:
            policy["settings"]["runtime"]["quantization"] = plan.quantization
        return policy

    def _runtime_mounts(self, plan, *, check_files=True):
        from .policy_plugins import call_plugin
        values = dict(self.environment)
        # Environment-file paths follow Compose's path convention.
        env_path = Path(plan.env_file)
        for line in env_path.read_text().splitlines() if env_path.is_file() else ():
            key, sep, value = line.partition("=")
            if sep and key.strip() not in values:
                value = value.strip().strip("\"'")
                if key.strip().endswith("_HOST_PATH") and value and not Path(value).is_absolute():
                    value = str((Path(plan.env_file).parent / value).resolve())
                values[key.strip()] = value
        mounts = call_plugin(self._plugin(plan), "runtime_mounts", self._policy_document(plan), self.repository_root, values)
        from .plugin_mounts import validate_runtime_mounts
        try:
            return validate_runtime_mounts(mounts, check_files=check_files)
        except ValueError as exc:
            raise ComposeDeploymentError(str(exc)) from exc

    def _policy_launch_request(self, plan, environment, checkpoint, bundle_root, mounts):
        binding = self._execution_binding(plan)
        if binding['engine'] != 'apptainer':
            return None
        from dataclasses import replace
        from ovlab_execution_sdk import Artifact, Endpoint, LaunchRequest, RuntimeMount
        from .execution_bindings import policy_requirements
        needs = policy_requirements(self._plugin(plan), self._policy_document(plan), self.repository_root, environment, mounts)
        needs = replace(needs, mounts=(
            RuntimeMount(str(bundle_root), '/opt/ovlab/configs'),
            RuntimeMount(str(checkpoint.host_path), checkpoint.container_path), *needs.mounts))
        names = ('OVLAB_RESOLVED_CHECKPOINT_ID', 'OVLAB_RESOLVED_CHECKPOINT_CONTAINER_PATH',
                 'OVLAB_CHECKPOINT_SOURCE_KIND', 'OVLAB_CHECKPOINT_REPOSITORY', 'OVLAB_CHECKPOINT_REVISION',
                 'OVLAB_CHECKPOINT_SHA256', 'OVLAB_CONFIG_BUNDLE_SHA256')
        values = {name: str(environment[name]) for name in names}
        values.update(OVLAB_ROOT='/opt/ovlab', OVLAB_PLUGIN_REGISTRY='/opt/ovlab/configs/plugins/registry.json',
            OVLAB_EXTENSION_REGISTRY='/opt/ovlab/configs/extensions/registry.json',
            OVLAB_LOCAL_PROFILE='/opt/ovlab/configs/plugins/runtime-profile.yaml',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HOME='/tmp/huggingface',
            HF_HUB_CACHE='/tmp/huggingface/hub', HF_MODULES_CACHE='/tmp/transformers-modules',
            OVLAB_EXECUTION_BACKEND=json.dumps(binding, sort_keys=True, separators=(',', ':')))
        for mount in mounts:
            if mount.get('environment'):
                values[mount['environment']] = mount['target']
        endpoint = Endpoint(**binding['endpoint'])
        return LaunchRequest('ovlab-policy-' + plan.project_name,
            Artifact('sif', binding['artifact'], binding['sha256']),
            ('ovlab', 'deploy', 'serve', environment['OVLAB_EXPERIMENT_CONFIG'],
             '--host', endpoint.host, '--port', str(endpoint.port), '--persistent'),
            needs, values, endpoint, 'host', gpu_device=environment.get('OVLAB_GPU_DEVICE', '0') if needs.gpu else None)

    @with_registry
    @planning_sources()
    def service_spec(self, plan, mounts=()):
        deploy = self._plugin(plan).descriptor["deployment"]
        from .plugin_mounts import validate_runtime_environment, validate_runtime_mounts
        mounts = validate_runtime_mounts(mounts)
        benchmark_deploy = self._benchmark(plan).descriptor["deployment"]
        benchmark_service = benchmark_deploy.get("benchmark_service", "benchmark")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", benchmark_service) or benchmark_service in {"reporting", "export"}:
            raise ComposeDeploymentError("benchmark declares an invalid or reserved service name")
        if benchmark_service == deploy["policy_service"]:
            raise ComposeDeploymentError("policy and benchmark service names collide")
        text = (Path(__file__).with_name("plugins") / "compose-template.json").read_text()
        for token, value in {"@POLICY@": deploy["policy_service"], "@BENCHMARK@": benchmark_service, "@PROFILE@": deploy["profile"], "@IMAGE@": deploy["image"], "@BENCHMARK_IMAGE@": benchmark_deploy["image"], "@BENCHMARK_IMAGE_ENV@": benchmark_deploy["image_env"]}.items():
            text = text.replace(token, value)
        document = json.loads(text)
        policy = document["services"][deploy["policy_service"]]
        benchmark = document["services"][benchmark_service]
        # Metric execution belongs only to the evaluation role. Policy workers
        # receive their existing model/benchmark contract without metric deps.
        benchmark["environment"]["OVLAB_METRIC_EXECUTION"] = "${OVLAB_METRIC_EXECUTION:?metric execution identity required}"
        for mount in mounts:
            # Both workers resolve the selected policy's static contract. Its
            # external adapter metadata must have the same container location.
            for service in (policy, benchmark):
                service["volumes"].append({"type": "bind", "source": mount["source"].replace("$", "$$"), "target": mount["target"], "read_only": True})
                if mount.get("environment"):
                    service["environment"][mount["environment"]] = mount["target"]
        from .execution_bindings import policy_requirements
        policy_needs = policy_requirements(self._plugin(plan), self._policy_document(plan),
                                          self.repository_root, self.environment, mounts)
        from .execution_backend import negotiate_policy
        negotiate_policy(self._execution_binding(plan), policy_needs)
        if set(policy_needs.environment) & set(policy["environment"]):
            raise ComposeDeploymentError("policy environment overlaps OVLAB-owned runtime configuration")
        policy["environment"].update({k: v.replace("$", "$$") for k, v in policy_needs.environment.items()})
        for mount in policy_needs.mounts:
            if not any(isinstance(row, dict) and row.get('target') == mount.target for row in policy['volumes']):
                policy['volumes'].append({'type': 'bind', 'source': mount.source.replace('$', '$$'),
                                          'target': mount.target, 'read_only': mount.read_only})
        if not policy_needs.gpu:
            policy.pop("gpus", None)
            for key in ("NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
                policy["environment"].pop(key, None)
        runtime, benchmark_needs = self._benchmark_runtime(plan)
        try:
            validate_runtime_environment(runtime.environment)
        except ValueError as exc:
            raise ComposeDeploymentError(str(exc)) from exc
        if set(runtime.environment) & set(benchmark["environment"]):
            raise ComposeDeploymentError("benchmark environment overlaps OVLAB-owned runtime configuration")
        benchmark["environment"].update({key: value.replace("$", "$$") for key, value in runtime.environment.items()})
        mount_rows = validate_runtime_mounts([
            {"source": mount.source, "target": mount.target, "required_files": list(mount.required_files)}
            for mount in runtime.mounts], protect_tmp=False)
        for mount, row in zip(runtime.mounts, mount_rows):
            benchmark["volumes"].append({"type": "bind", "source": row["source"].replace("$", "$$"), "target": row["target"], "read_only": mount.read_only})
        if not runtime.requires_gpu:
            benchmark.pop("gpus", None)
            for key in ("NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
                benchmark["environment"].pop(key, None)
        if self.environment.get("OVLAB_DEBUG") == "1":
            for service in (policy, benchmark):
                service["command"].insert(0, "--debug")
        from .execution_backend import wire_policy_services
        return wire_policy_services(document, deploy["policy_service"], benchmark_service,
                                    self._execution_binding(plan), policy_needs, benchmark_needs)

    @contextmanager
    def _compose_spec(self, plan, mounts):
        path = Path(plan.compose_files[-1])
        try:
            with path.open("x") as stream:
                json.dump(self.service_spec(plan, mounts), stream, indent=2)
            yield
        finally:
            # Only files created by this context may be removed.
            if 'stream' in locals(): path.unlink(missing_ok=True)

    def __init__(
        self,
        repository_root: str | Path,
        *,
        environment: Mapping[str, str] | None = None,
        runner: Callable[..., object] = subprocess.run,
    ) -> None:
        self.repository_root = Path(repository_root).resolve()
        self.environment = dict(os.environ if environment is None else environment)
        self.runner = runner

    def _inside_repository(self, value: str | Path, *, kind: str, must_exist: bool = True) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.repository_root / path
        path = path.resolve()
        if not path.is_relative_to(self.repository_root):
            raise ValueError(f"{kind} must be inside the OVLAB repository: {path}")
        if must_exist and not path.is_file():
            raise ValueError(f"{kind} does not exist: {path}")
        return path

    @staticmethod
    def _project_slug(experiment: str, profile: str, process_id: int) -> str:
        stem = Path(experiment).stem
        slug = re.sub(r"[^a-z0-9]+", "-", f"{stem}-{profile}".lower()).strip("-")
        return f"ovlab-{slug[:40]}-{process_id}"

    @with_registry
    @planning_sources()
    def plan(
        self,
        experiment: str | Path,
        *,
        profile: str | None = None,
        renderer: str | None = None,
        execution_profile: str | None = None,
        quantization: str | None = None,
        env_file: str | Path | None = None,
        local_profile: str | Path | None = None,
        offline: bool | None = None,
        project_name: str | None = None,
    ) -> ComposeDeploymentPlan:
        from .config_paths import resolve_config_path

        resolver = ConfigBundleBuilder(self.repository_root)
        experiment_path = resolve_config_path(experiment, self.repository_root, "experiments/evaluation")
        experiment_reference = resolver.references.reference(experiment_path)
        experiment_doc = resolver.load_component(experiment_reference, "experiment")
        configured = experiment_doc.get("deployment")
        if configured is None:
            raise ValueError(
                "experiment does not declare deployment.profile and deployment.renderer; "
                "add the portable deployment block"
            )
        from .execution_bindings import evaluation_placement
        bindings, selected_backend = evaluation_placement(configured, self.environment)
        selected_profile = profile or configured["profile"]
        selected_renderer = renderer or configured.get("renderer", "")
        selected_execution = execution_profile or configured.get("execution_profile")
        offline = configured.get("offline", False) if offline is None else offline
        reporting = experiment_doc.get("reporting", {})
        reporting_enabled = reporting.get("enabled", True)
        reporting_config = reporting.get("config") or self.environment.get("OVLAB_REPORT_CONFIG")
        if not isinstance(reporting_config, str) or not reporting_config:
            raise ValueError("experiment requires an explicit reporting.config report module selection")

        policy_reference = experiment_doc["components"]["policy"]
        policy_path = resolver.references.source(policy_reference)
        if not policy_path.is_file():
            raise ValueError(f"experiment policy configuration does not exist: {policy_reference}")
        policy_doc = resolver.load_component(policy_reference, "policy")
        policy_type = policy_doc.get("type")
        from .policy_plugins import plugin_for_type
        deploy = plugin_for_type(policy_type, self.repository_root, provider=policy_doc.get("provider")).descriptor.get("deployment", {})
        benchmark_doc = resolver.load_component(experiment_doc["components"]["benchmark"], "benchmark")
        from .benchmark_plugins import benchmark_for_document
        benchmark_owner = benchmark_for_document(benchmark_doc, self.repository_root)
        benchmark_deploy = benchmark_owner.descriptor["deployment"]
        execution_profiles = benchmark_owner.descriptor.get("execution_profiles", {})
        if selected_renderer and not selected_execution and selected_renderer not in execution_profiles:
            raise ComposeDeploymentError(f"benchmark does not support execution alias {selected_renderer!r}")
        selected_execution = (selected_execution or execution_profiles.get(selected_renderer)
                              or benchmark_owner.descriptor.get("default_execution_profile"))
        required_profile = deploy.get("profile")
        if required_profile is None:
            raise ValueError(f"policy type {policy_type!r} has no Docker deployment profile")
        if selected_profile != required_profile:
            raise ValueError(
                f"deployment profile {selected_profile!r} is incompatible with policy type "
                f"{policy_type!r}; expected {required_profile!r}"
            )

        if quantization is not None and (not isinstance(quantization, str) or not quantization):
            raise ConfigSchemaError("quantization must name a plugin-supported profile")
        selected_quantization = quantization or policy_doc["settings"]["runtime"]["quantization"]
        if selected_quantization not in deploy.get("quantization", ["none"]):
            raise ConfigSchemaError(f"plugin {policy_type} does not support quantization {selected_quantization}")
        quantization_source = "cli" if quantization is not None else "policy"

        profile_source = "cli" if profile is not None else "experiment"
        renderer_source = "cli" if renderer is not None else "experiment" if "renderer" in configured else "benchmark"
        execution_source = "cli" if execution_profile is not None else "experiment" if configured.get("execution_profile") else "benchmark"
        profile = selected_profile
        renderer = selected_renderer

        selected_env = (
            env_file
            or self.environment.get("OVLAB_COMPOSE_ENV_FILE")
            or self.repository_root / "deploy/compose/.env"
        )
        env_path = self._inside_repository(selected_env, kind="execution environment file", must_exist=selected_backend == "compose")
        local_profile_path = None
        selected_local_profile = local_profile or self.environment.get("OVLAB_LOCAL_PROFILE")
        if selected_local_profile is not None:
            candidate = Path(selected_local_profile).expanduser()
            if not candidate.is_absolute():
                candidate = self.repository_root / candidate
            if not candidate.is_file():
                raise ValueError(f"local profile does not exist: {candidate.resolve()}")
            local_profile_path = str(candidate.resolve())
        base = self.repository_root / "deploy/compose/compose.yaml"
        files = [base]

        project = project_name or self._project_slug(experiment_reference, profile, os.getpid())
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
            raise ValueError("Compose project name must contain only lowercase letters, digits, '_' or '-'")

        files.append(base.parent / f".ovlab-{project}.json")
        common: list[str] = [
            "docker", "compose", "--env-file", str(env_path), "--project-name", project,
        ]
        for compose_file in files:
            common.extend(("--file", str(compose_file)))
        common.extend(("--profile", profile))
        benchmark = benchmark_deploy.get("benchmark_service", "benchmark")
        return ComposeDeploymentPlan(
            experiment=experiment_reference,
            execution=bindings,
            backend=selected_backend,
            plugin_type=policy_type,
            policy_provider=policy_doc.get("provider", ""),
            benchmark_provider=str(benchmark_owner.ref),
            profile=profile,
            renderer=renderer,
            execution_profile=selected_execution,
            execution_profile_source=execution_source,
            profile_source=profile_source,
            renderer_source=renderer_source,
            quantization=selected_quantization,
            quantization_source=quantization_source,
            project_name=project,
            env_file=str(env_path),
            local_profile=local_profile_path,
            offline=offline,
            benchmark_service=benchmark,
            reporting_enabled=reporting_enabled,
            reporting_config=reporting_config,
            compose_files=tuple(str(path) for path in files),
            config_command=tuple((*common, "config", "--quiet")),
            up_command=tuple((
                *common, "up", "--pull", "never", "--no-build",
                "--exit-code-from", benchmark,
            )),
            status_command=tuple((*common, "ps", "--all", "--format", "json")),
            down_command=tuple((*common, "down", "--volumes", "--remove-orphans")),
            postprocess_command=tuple((
                *common, "--profile", "reporting", "run", "--rm", "--no-deps", "reporting",
            )),
        )

    def _execute(self, command: Sequence[str], environment: Mapping[str, str]):
        return self.runner(
            list(command),
            cwd=self.repository_root,
            env=dict(environment),
            text=True,
            stdout=sys.stderr,
            stderr=sys.stderr,
            check=False,
        )

    def _execute_up(self, plan: ComposeDeploymentPlan, environment: Mapping[str, str]):
        # Compose attaches to containers through a line-oriented log stream.
        # Container carriage returns therefore cannot update the host terminal.
        # Stream its lines and redraw benchmark snapshots on the host instead.
        if self.runner is not subprocess.run:
            return self._execute(plan.up_command, environment)
        output = _ComposeProgressOutput(sys.stderr, plan.benchmark_service)
        try:
            with subprocess.Popen(
                list(plan.up_command), cwd=self.repository_root, env=dict(environment),
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1,
            ) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    output.write(line)
                return subprocess.CompletedProcess(plan.up_command, process.wait())
        finally:
            output.close()

    def _service_statuses(
        self,
        plan: ComposeDeploymentPlan,
        environment: Mapping[str, str],
    ) -> tuple[dict[str, object], ...]:
        completed = self.runner(
            list(plan.status_command),
            cwd=self.repository_root,
            env=dict(environment),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode != 0:
            raise ComposeDeploymentError(
                f"Docker Compose service-status inspection failed with exit code "
                f"{completed.returncode}"
            )
        try:
            rows = tuple(
                json.loads(line) for line in (completed.stdout or "").splitlines() if line.strip()
            )
        except (TypeError, json.JSONDecodeError) as exc:
            raise ComposeDeploymentError("Docker Compose returned malformed service status") from exc
        services = {row.get("Service"): row for row in rows if isinstance(row, dict)}
        expected = ((self._plugin(plan).descriptor["deployment"]["policy_service"], plan.benchmark_service)
                    if self._managed_policy(plan) else (plan.benchmark_service,))
        missing = [service for service in expected if service not in services]
        if missing:
            raise ComposeDeploymentError(
                f"Docker Compose did not report required services: {', '.join(missing)}"
            )
        return tuple(
            {
                "Service": services[service].get("Service"),
                "State": services[service].get("State"),
                "Health": services[service].get("Health"),
                "ExitCode": services[service].get("ExitCode"),
            }
            for service in expected
        )

    @staticmethod
    def _status_failure(statuses: Sequence[Mapping[str, object]]) -> ComposeDeploymentError | None:
        failures = []
        for row in statuses:
            exit_code = row.get("ExitCode")
            if type(exit_code) is not int:
                failures.append(f"{row.get('Service', 'unknown')} has no integer exit code")
            elif exit_code != 0:
                failures.append(f"{row.get('Service', 'unknown')} exited with code {exit_code}")
        if failures:
            return ComposeDeploymentError("Docker Compose service failure: " + "; ".join(failures))
        return None

    def _environment_value(self, plan: ComposeDeploymentPlan, key: str) -> str | None:
        value = self.environment.get(key)
        if value is None and Path(plan.env_file).is_file():
            for raw_line in Path(plan.env_file).read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                candidate_key, candidate = line.split("=", 1)
                if candidate_key.strip() == key:
                    value = candidate.strip().strip("\"'")
                    break
        return value

    def _bind_source(self, plan: ComposeDeploymentPlan, key: str) -> Path | None:
        value = self._environment_value(plan, key)
        if not value or "${" in value:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(plan.compose_files[0]).parent / path
        return path.resolve()

    @staticmethod
    def _ensure_scoped_directory(base: Path, target: Path) -> None:
        """Make each new experiment parent writable by the reporting group."""
        if not target.is_relative_to(base):
            raise ComposeDeploymentError(f"experiment output escapes managed root: {target}")
        current = base
        for part in target.relative_to(base).parts:
            current = current / part
            if current.is_symlink():
                raise ComposeDeploymentError(f"experiment output cannot be a symlink: {current}")
            current.mkdir(mode=0o2770, exist_ok=True)
            if current.stat().st_uid == os.getuid():
                current.chmod(0o2770)

    def _preflight_bind_sources(self, plan: ComposeDeploymentPlan) -> None:
        runs = self._bind_source(plan, "OVLAB_RUNS_ROOT")
        if runs is None:
            raise ComposeDeploymentError(
                "OVLAB_RUNS_ROOT must resolve to a host directory"
            )
        if not runs.exists():
            runs.mkdir(mode=0o2770, parents=True)
            runs.chmod(0o2770)
        if not runs.is_dir():
            raise ComposeDeploymentError(f"OVLAB_RUNS_ROOT is not a directory: {runs}")
        exports = self._bind_source(plan, "OVLAB_EXPORTS_ROOT") or (runs.parent / "exports")
        if not exports.exists():
            exports.mkdir(mode=0o2770, parents=True)
            exports.chmod(0o2770)
        if not exports.is_dir():
            raise ComposeDeploymentError(f"OVLAB_EXPORTS_ROOT is not a directory: {exports}")
        scope = ExperimentScope.from_environment(self.environment)
        if scope is None:
            output_paths = (
                exports / name for name in (
                    "train", "evaluate", "train/derived", "train/interactive",
                    "evaluate/derived", "evaluate/interactive", "evaluate/isolated",
                    "evaluate/grouped",
                )
            )
        else:
            run_output = scope.runs_root(runs, "evaluate")
            self._ensure_scoped_directory(runs, run_output)
            output_paths = (
                scope.exports_root(exports, category) / kind
                for category in ("train", "evaluate")
                for kind in ("grouped", "isolated", "interactive")
            )
        for output in output_paths:
            if not output.exists():
                if scope is None:
                    output.mkdir(mode=0o2770, parents=True)
                    output.chmod(0o2770)
                else:
                    self._ensure_scoped_directory(exports, output)
            if not output.is_dir():
                raise ComposeDeploymentError(f"report output path is not a directory: {output}")

    @with_registry
    def _preflight_images(self, plan: ComposeDeploymentPlan) -> dict[str, str]:
        rebuild_roles = []
        image_ids = {}
        for variable, default, role in self._profile_images(plan):
            image = self._environment_value(plan, variable) or default
            expected_contract = self._image_contract(role)
            from .execution_artifacts import from_environment
            artifacts = from_environment(self.environment)
            if artifacts is not None:
                from types import SimpleNamespace
                info = artifacts.inspect(image)
                completed = SimpleNamespace(returncode=0, stdout=json.dumps(info))
            else:
                completed = self.runner(
                    [
                        "docker", "image", "inspect", "--format",
                        '{"id":{{json .Id}},"labels":{{json .Config.Labels}}}',
                        image,
                    ],
                    cwd=self.repository_root,
                    env=dict(self.environment),
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if completed.returncode != 0:
                raise ComposeDeploymentError(
                    f"required image is unavailable: {image}; build it with "
                    f"bash deploy/scripts/build-images.sh {role}"
                )
            try:
                metadata = json.loads(completed.stdout or "null")
                if not isinstance(metadata, dict): raise ValueError("image metadata must be a mapping")
                labels = metadata.get("labels") or {}
                if not isinstance(labels, dict): raise ValueError("image labels must be a mapping")
                image_id = metadata.get("id")
                if not isinstance(image_id, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None:
                    raise ValueError("image identity must be an immutable Docker image ID")
                image_ids[role] = image_id
            except (ValueError, TypeError) as exc:
                raise ComposeDeploymentError(f"image {image} returned invalid OCI labels") from exc
            contract = labels.get(self._IMAGE_CONTRACT_LABEL)
            if contract != expected_contract:
                rebuild_roles.append((image, role, expected_contract, contract or "missing"))
            elif role in {self._plugin(plan).descriptor["deployment"]["role"], self._benchmark(plan).descriptor["deployment"]["role"]}:
                from .plugin_identity import verify_plugin_image
                try:
                    verify_plugin_image(labels, self.repository_root, role)
                except ValueError as exc:
                    rebuild_roles.append((image, role, "registered plugin identity", str(exc)))
        if rebuild_roles:
            details = []
            for image, _role, expected_contract, contract in rebuild_roles:
                details.append(
                    f"  - {image}: deployment format mismatch "
                    f"(expected {expected_contract!r}, found {contract!r})"
                )
            roles = " ".join(role for _image, role, *_labels in rebuild_roles)
            raise ComposeDeploymentError(
                "local deployment images need rebuilding:\n"
                + "\n".join(details)
                + "\nRebuild them with:\n"
                + f"  bash deploy/scripts/build-images.sh {roles}"
            )

        return image_ids

    def _metric_selection(self, plan):
        from .extensions import ExtensionCatalog
        from .module_execution import metric_selection_for_experiment
        catalog = ExtensionCatalog(self.repository_root, environment=self.environment, offline=plan.offline)
        return metric_selection_for_experiment(self.repository_root, plan.experiment, catalog=catalog)

    def _prepare_metric_execution(self, plan, image_ids, *, bundle=None):
        from .extensions import ExtensionCatalog
        from .module_execution import module_store_root, prepare_metric_execution, verify_metric_selection_bundle
        benchmark = self._benchmark(plan).descriptor["deployment"]
        selection = self._metric_selection(plan)
        if bundle is not None:
            verify_metric_selection_bundle(bundle, selection)
        runs = self._bind_source(plan, "OVLAB_RUNS_ROOT")
        values = dict(self.environment)
        for key in ("OVLAB_MODULE_STORE", "OVLAB_DATA_ROOT"):
            value = self._environment_value(plan, key)
            if value is not None:
                values[key] = value
        def runner(command, **kwargs):
            return self.runner(command, cwd=self.repository_root, env=dict(self.environment), **kwargs)
        return prepare_metric_execution(
            self.repository_root, selection,
            benchmark_image=image_ids.get(benchmark["role"]) or self._environment_value(plan, benchmark["image_env"]) or benchmark["image"],
            reporting_image=image_ids.get("reporting") or self._environment_value(plan, "OVLAB_REPORTING_IMAGE") or "ovlab-reporting:local",
            store_root=module_store_root(self.repository_root, environment=values, runs_root=runs),
            offline=plan.offline, runner=runner,
            catalog=ExtensionCatalog(self.repository_root, environment=self.environment, offline=plan.offline))

    def _report_selection(self, plan):
        from .extensions import ExtensionCatalog
        from .report_execution import validate_report_capabilities
        from .report_selection import resolve_report_selection
        selected = resolve_report_selection(plan.reporting_config, self.repository_root,
            catalog=ExtensionCatalog(self.repository_root, environment=self.environment, offline=plan.offline))
        validate_report_capabilities(selected,
            output_kinds=("isolated", "html") if plan.reporting_enabled else ("isolated",),
            run_categories=("evaluate",), canonical_schemas=("ovlab-run/1.0.0",))
        return selected

    def _prepare_report_execution(self, plan, image_ids):
        from .extensions import ExtensionCatalog
        from .module_execution import module_store_root
        from .report_execution import prepare_report_execution
        selected = self._report_selection(plan)
        values = dict(self.environment)
        for key in ("OVLAB_MODULE_STORE", "OVLAB_DATA_ROOT"):
            value = self._environment_value(plan, key)
            if value is not None:
                values[key] = value
        def runner(command, **kwargs):
            return self.runner(command, cwd=self.repository_root, env=dict(self.environment), **kwargs)
        execution = prepare_report_execution(self.repository_root, selected,
            reporting_image=image_ids.get("reporting") or self._environment_value(plan, "OVLAB_REPORTING_IMAGE") or "ovlab-reporting:local",
            store_root=module_store_root(self.repository_root, environment=values, runs_root=self._bind_source(plan, "OVLAB_RUNS_ROOT")),
            offline=plan.offline, runner=runner,
            catalog=ExtensionCatalog(self.repository_root, environment=self.environment, offline=plan.offline))
        return selected, execution

    def _managed_checkpoint_root(self, plan: ComposeDeploymentPlan) -> Path:
        explicit = self._environment_value(plan, "OVLAB_MANAGED_CHECKPOINTS_ROOT")
        if explicit:
            path = Path(explicit).expanduser()
            if not path.is_absolute():
                path = Path(plan.compose_files[0]).parent / path
            return path.resolve()
        runs = self._bind_source(plan, "OVLAB_RUNS_ROOT")
        if runs is None:
            raise ComposeDeploymentError("cannot derive managed checkpoint storage without OVLAB_RUNS_ROOT")
        return (runs.parent / "checkpoints/huggingface").resolve()

    def _resolve_checkpoint(self, plan: ComposeDeploymentPlan):
        from .checkpointing import (
            CheckpointResolver,
            LatestCheckpointSelection,
            checkpoint_spec,
            default_global_cache,
            local_checkpoint_override,
        )
        spec = checkpoint_spec(self.repository_root, plan.experiment)
        workflow_path = self.environment.get('OVLAB_WORKFLOW_CHECKPOINT_PATH')
        workflow_id = self.environment.get('OVLAB_WORKFLOW_CHECKPOINT_ID')
        if workflow_path is not None or workflow_id is not None:
            from .checkpointing import ResolvedCheckpoint, verify_checkpoint
            if not workflow_path or workflow_id != spec.resource_id or isinstance(spec, LatestCheckpointSelection):
                raise ComposeDeploymentError('workflow checkpoint binding differs from the selected immutable resource')
            snapshot = Path(workflow_path).expanduser()
            if not snapshot.is_absolute() or snapshot.is_symlink():
                raise ComposeDeploymentError('workflow checkpoint must be an absolute regular snapshot directory')
            snapshot = snapshot.resolve()
            count = verify_checkpoint(spec, snapshot)
            return ResolvedCheckpoint(spec, snapshot, f'/checkpoints/resolved/{spec.resource_id}',
                                      'workflow-training-output', count, False)
        global_value = self._environment_value(plan, "OVLAB_GLOBAL_HF_CACHE")
        global_cache = (
            Path(global_value).expanduser().resolve()
            if global_value else default_global_cache(self.environment).resolve()
        )
        local_path = local_checkpoint_override(plan.local_profile, spec.resource_id)
        resolver = CheckpointResolver(
            global_cache=global_cache,
            managed_cache=self._managed_checkpoint_root(plan),
            progress=lambda message: print(
                f"ovlab: checkpoint: {message}", file=sys.stderr, flush=True
            ),
        )
        if isinstance(spec, LatestCheckpointSelection):
            if spec.mode == "remote/main" and plan.offline:
                raise ComposeDeploymentError("remote/main requires online deployment; use local/main for offline deployment")
            return resolver.resolve_latest(
                spec.resource_id, spec.repo_id, local_path=local_path,
                mode=spec.mode, allow_download=not plan.offline,
            )
        return resolver.resolve(spec, local_path=local_path, offline=plan.offline)

    @staticmethod
    def _run_directories(root: Path | None, scope: ExperimentScope | None = None) -> set[Path]:
        if root is None or not root.is_dir():
            return set()
        if scope is not None:
            selected = scope.runs_root(root, "evaluate")
            return {path.resolve() for path in selected.iterdir() if path.is_dir()} if selected.is_dir() else set()
        paths = {path.resolve() for path in (root / "evaluate").iterdir() if path.is_dir()} if (root / "evaluate").is_dir() else set()
        paths.update(path.resolve() for path in root.iterdir() if path.is_dir() and path.name not in {"train", "evaluate"})
        return paths

    @with_registry
    @preview_sources
    def run(self, plan: ComposeDeploymentPlan, *, dry_run: bool = False) -> dict[str, object]:
        if plan.backend == "engines":
            from .evaluation_execution import EngineEvaluation
            return EngineEvaluation(self.repository_root, environment=self.environment).run(plan, dry_run=dry_run)
        if self.environment.get("OVLAB_ROLLOUT_WORKERS"):
            raise ComposeDeploymentError("OVLAB_ROLLOUT_WORKERS requires independent execution engines, unsupported in Compose")
        bundle_builder = ConfigBundleBuilder(self.repository_root)
        bundle = bundle_builder.build(
            plan.experiment,
            plan.execution_profile or self._benchmark(plan).descriptor.get("execution_profiles", {}).get(plan.renderer) or self._benchmark(plan).descriptor.get("default_execution_profile"),
            quantization=plan.quantization if plan.quantization_source == "cli" else None,
        )
        if dry_run:
            from .module_execution import metric_execution_plan
            from .report_execution import report_execution_plan
            benchmark = self._benchmark(plan).descriptor["deployment"]
            return {
                **plan.document(side_effects_performed=False),
                "config_bundle": bundle.summary(),
                "plugin_services": self.service_spec(plan, self._runtime_mounts(plan, check_files=False)),
                "metric_execution": metric_execution_plan(self._metric_selection(plan),
                    benchmark_image=self._environment_value(plan, benchmark["image_env"]) or benchmark["image"],
                    reporting_image=self._environment_value(plan, "OVLAB_REPORTING_IMAGE") or "ovlab-reporting:local"),
                "report_execution": report_execution_plan(self._report_selection(plan),
                    reporting_image=self._environment_value(plan, "OVLAB_REPORTING_IMAGE") or "ovlab-reporting:local"),
            }
        from .execution_backend import preflight_policy
        binding = self._execution_binding(plan)
        expected_labels = None
        if binding['engine'] == 'apptainer':
            from .plugin_identity import PLUGIN_BUILD_LABEL, plugin_build_identity
            role = self._plugin(plan).descriptor['deployment']['role']
            expected_labels = {'io.github.ovlab.role': role,
                PLUGIN_BUILD_LABEL: plugin_build_identity(self.repository_root, role),
                'io.github.ovlab.deployment.contract': self._POLICY_CONTRACT}
        preflight_policy(binding, expected_labels=expected_labels)
        # Negotiate every role before image/module work or checkpoint acquisition.
        self.service_spec(plan, self._runtime_mounts(plan, check_files=False))
        self._preflight_bind_sources(plan)
        datasets_root = self._bind_source(plan, "OVLAB_DATASETS_PATH")
        image_ids = self._preflight_images(plan) or {}
        metric_execution = self._prepare_metric_execution(plan, image_ids, bundle=bundle)
        report_execution = self._prepare_report_execution(plan, image_ids)
        if metric_execution is not None:
            benchmark_role = self._benchmark(plan).descriptor["deployment"]["role"]
            image_ids[benchmark_role] = metric_execution["evaluation"]["image_id"]
        mounts = self._runtime_mounts(plan)
        from .plugin_mounts import validate_runtime_mounts
        from .execution_bindings import policy_requirements
        policy_needs = policy_requirements(self._plugin(plan), self._policy_document(plan), self.repository_root, self.environment, mounts)
        validate_runtime_mounts([{"source": mount.source, "target": mount.target, "required_files": list(mount.required_files)}
                                 for mount in policy_needs.mounts], check_files=True)
        _, benchmark_needs = self._benchmark_runtime(plan)
        validate_runtime_mounts([{"source": mount.source, "target": mount.target, "required_files": list(mount.required_files)}
                                 for mount in benchmark_needs.mounts], check_files=True, protect_tmp=False)
        checkpoint = self._resolve_checkpoint(plan)
        with ExitStack() as gpu_locks, bundle_builder.materialize(bundle) as bundle_root, self._compose_spec(plan, mounts):
            gpu_device = gpu_locks.enter_context(self._gpu_lease(plan, policy_needs, benchmark_needs))
            environment = {
                **self.environment,
                **({"OVLAB_GPU_DEVICE": gpu_device} if gpu_device else {}),
                "OVLAB_EXPERIMENT_CONFIG": (
                    f"/opt/ovlab/configs/{bundle.experiment}"
                ),
                "OVLAB_EXECUTION_PROFILE": (
                    f"/opt/ovlab/configs/{bundle.execution_profile}" if bundle.execution_profile else ""
                ),
                "OVLAB_CONFIG_BUNDLE_PATH": str(bundle_root),
                "OVLAB_CONFIG_BUNDLE_SHA256": bundle.sha256,
                "OVLAB_DEPLOYMENT_PROFILE": plan.profile,
                "OVLAB_DATASETS_PATH": str(datasets_root) if datasets_root is not None else "",
                "OVLAB_HOST_ARTIFACT_GID": self.environment.get(
                    "OVLAB_HOST_ARTIFACT_GID", str(os.getgid())
                ),
                "OVLAB_RESOLVED_CHECKPOINT_ID": checkpoint.spec.resource_id,
                "OVLAB_RESOLVED_CHECKPOINT_PATH": str(checkpoint.host_path),
                "OVLAB_RESOLVED_CHECKPOINT_CONTAINER_PATH": checkpoint.container_path,
                "OVLAB_CHECKPOINT_SOURCE_KIND": checkpoint.source_kind,
                "OVLAB_CHECKPOINT_REPOSITORY": checkpoint.spec.repo_id,
                "OVLAB_CHECKPOINT_REVISION": checkpoint.spec.revision,
                "OVLAB_CHECKPOINT_SHA256": checkpoint.spec.expected_sha256,
                "OVLAB_REPORT_RUNS_CONTAINER_ROOT": str(self._bind_source(plan, "OVLAB_RUNS_ROOT")),
                "OVLAB_REPORT_EXPORTS_CONTAINER_ROOT": str(self._bind_source(plan, "OVLAB_EXPORTS_ROOT")
                    or self._bind_source(plan, "OVLAB_RUNS_ROOT").parent / "exports"),
            }
            deploy = self._plugin(plan).descriptor["deployment"]
            if metric_execution is not None:
                environment["OVLAB_METRIC_EXECUTION"] = json.dumps(metric_execution, sort_keys=True, separators=(",", ":"))
                environment["OVLAB_MODULE_ARTIFACT_ROOT"] = "/opt/ovlab/module-artifact"
            environment["OVLAB_POLICY_IMAGE"] = image_ids.get(deploy["role"]) or self._environment_value(plan, deploy["image_env"]) or deploy["image"]
            for variable, _default, role in self._profile_images(plan):
                if role in image_ids:
                    if role != deploy["role"]: environment[variable] = image_ids[role]
                    environment["OVLAB_POLICY_IMAGE_DIGEST" if role == deploy["role"] else variable + "_DIGEST"] = image_ids[role]
            self._preflight_contracts(plan, environment, checkpoint, bundle_root)
            runs_root = self._bind_source(plan, "OVLAB_RUNS_ROOT")
            scope = ExperimentScope.from_environment(self.environment)
            if scope is not None:
                environment["OVLAB_EVALUATION_OUTPUT_ROOT"] = str(
                    scope.runs_root(Path("/var/lib/ovlab/runs"), "evaluate")
                )
            runs_before = self._run_directories(runs_root, scope)
            checked = self._execute(plan.config_command, environment)
            if checked.returncode != 0:
                raise ComposeDeploymentError(
                    f"Docker Compose configuration failed with exit code {checked.returncode}"
                )

            run_error: ComposeDeploymentError | None = None
            service_statuses: tuple[dict[str, object], ...] = ()
            from .execution_backend import policy_process
            request = self._policy_launch_request(plan, environment, checkpoint, bundle_root, mounts)
            try:
                with policy_process(self._execution_binding(plan), request):
                    completed = self._execute_up(plan, environment)
                if completed.returncode != 0:
                    run_error = ComposeDeploymentError(
                        f"Docker Compose benchmark failed with exit code {completed.returncode}"
                    )
                try:
                    service_statuses = self._service_statuses(plan, environment)
                    status_error = self._status_failure(service_statuses)
                    if status_error is not None:
                        run_error = status_error if run_error is None else ComposeDeploymentError(
                            f"{run_error}; {status_error}"
                        )
                except ComposeDeploymentError as exc:
                    run_error = exc if run_error is None else ComposeDeploymentError(
                        f"{run_error}; {exc}"
                    )
            finally:
                cleaned = self._execute(plan.down_command, environment)
            if cleaned.returncode != 0:
                cleanup_error = ComposeDeploymentError(
                    f"Docker Compose cleanup failed with exit code {cleaned.returncode}"
                )
                if run_error is not None:
                    raise ComposeDeploymentError(f"{run_error}; {cleanup_error}") from run_error
                raise cleanup_error
            if run_error is not None:
                raise run_error
            new_runs = sorted(
                str(path) for path in self._run_directories(runs_root, scope) - runs_before
            )
            if len(new_runs) != 1:
                raise ComposeDeploymentError(
                    "completed benchmark must create exactly one canonical run; "
                    f"observed {len(new_runs)} new run directories"
                )
            run_path = Path(new_runs[0])
            gpu_locks.close()
            tracking = track_run("eval", run_path, self.environment)
            exports_root = self._bind_source(plan, "OVLAB_EXPORTS_ROOT") or (runs_root.parent / "exports")
            derived_root = exports_root / "evaluate" / "derived" if scope is None else scope.exports_root(exports_root, "evaluate") / "interactive"
            postprocess_environment = {
                **environment,
                "OVLAB_REPORT_RUN_ID": run_path.name,
                "OVLAB_REPORT_CONFIG": plan.reporting_config,
                "OVLAB_REPORT_ENABLED": "true" if plan.reporting_enabled else "false",
                "OVLAB_DERIVED_DISPLAY_ROOT": str(derived_root),
                "OVLAB_EXPORTS_DISPLAY_ROOT": str(exports_root),
            }
            if report_execution is not None:
                selected_report, report_receipt = report_execution
                postprocess_environment.update({
                    "OVLAB_REPORTING_IMAGE": report_receipt["report"]["image_id"],
                    "OVLAB_REPORTING_IMAGE_DIGEST": report_receipt["report"]["image_id"],
                    "OVLAB_REPORT_SELECTION": json.dumps(selected_report.document(), sort_keys=True, separators=(",", ":")),
                    "OVLAB_REPORT_EXECUTION": json.dumps(report_receipt, sort_keys=True, separators=(",", ":")),
                    "OVLAB_MODULE_ARTIFACT_ROOT": "/opt/ovlab/module-artifact",
                })
            published = self._execute(plan.postprocess_command, postprocess_environment)
            if published.returncode != 0:
                raise ComposeDeploymentError(
                    "canonical benchmark run completed and remains authoritative at "
                    f"{run_path}, but isolated reporting failed with exit code "
                    f"{published.returncode}"
                )
        result = {
            "deployment": "docker-compose",
            "experiment": plan.experiment,
            "profile": plan.profile,
            "renderer": plan.renderer,
            "quantization": plan.quantization,
            "quantization_source": plan.quantization_source,
            "project_name": plan.project_name,
            "gpu_device": gpu_device,
            "status": "completed",
            "cleanup": "completed",
            "runs_root": None if runs_root is None else str(runs_root),
            "datasets_root": str(datasets_root) if datasets_root is not None else None,
            "new_run_paths": new_runs,
            "run_path": new_runs[0],
            "postprocessing": {
                "status": "completed",
                "service": "reporting",
                "run_id": Path(new_runs[0]).name,
                "report_enabled": plan.reporting_enabled,
                "report_config": plan.reporting_config,
                "canonical_run_modified": False,
            },
            "service_statuses": list(service_statuses),
            "checkpoint": checkpoint.as_dict(),
            "config_bundle": bundle.summary(),
            "side_effects_performed": True,
        }
        if tracking:
            result["wandb"] = tracking
        if metric_execution is not None:
            result["metric_execution"] = metric_execution
        return result

    def _preflight_contracts(self, plan, environment, checkpoint, bundle_root):
        """Use the selected worker SDK before starting either runtime service."""
        benchmark = self._benchmark(plan).descriptor["deployment"]
        image = environment.get(benchmark["image_env"], benchmark["image"])
        command = ["docker", "run", "--rm", "--network", "none", "--read-only",
                   "--user", "10001:10001", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
                   "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,uid=10001,gid=10001,mode=0700",
                   "--mount", f"type=bind,source={bundle_root},target=/opt/ovlab/configs,readonly",
                   "--mount", f"type=bind,source={checkpoint.host_path},target={checkpoint.container_path},readonly"]
        from .plugin_mounts import docker_bind
        mounts = self._runtime_mounts(plan)
        for mount in mounts:
            command.extend(("--mount", docker_bind(mount["source"], mount["target"])))
        controls = {key: value for key, value in environment.items()
                    if key.startswith("OVLAB_") and key not in {"OVLAB_LOCAL_PROFILE", "OVLAB_ROOT"}}
        controls.update(OVLAB_ROOT="/opt/ovlab", OVLAB_PLUGIN_REGISTRY="/opt/ovlab/configs/plugins/registry.json",
                        OVLAB_EXTENSION_REGISTRY="/opt/ovlab/configs/extensions/registry.json",
                        OVLAB_LOCAL_PROFILE="/opt/ovlab/configs/plugins/runtime-profile.yaml")
        controls.update({mount["environment"]: mount["target"] for mount in mounts if mount.get("environment")})
        for key, value in sorted(controls.items()):
            command.extend(("--env", f"{key}={value}"))
        command += [image, "config", "validate", environment["OVLAB_EXPERIMENT_CONFIG"], "--mode", "runtime", "--json"]
        completed = self._execute(command, environment)
        if completed.returncode:
            raise ComposeDeploymentError("declared plugin/task/metric compatibility preflight failed before runtime startup")

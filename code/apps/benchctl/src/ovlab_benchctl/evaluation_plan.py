"""Resolve one evaluation plan without importing the CLI or runtime backends."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess

from .config_bundle import ConfigBundleBuilder
from .errors import ConfigSchemaError
from .policy_plugins import with_registry
from .source_checks import planning_sources


class EvaluationDeploymentError(RuntimeError):
    """A deployment could not be prepared, executed or cleaned up."""


@dataclass(frozen=True)
class EvaluationPlan:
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
    bind_directory: Path
    plugin_type: str = ""
    benchmark_provider: str = ""
    policy_provider: str = ""
    execution_profile: str | None = None
    execution_profile_source: str = "benchmark"
    execution: dict = field(default_factory=dict)
    backend: str = "compose"

    @property
    def compose_files(self) -> tuple[str, str]:
        return (str(self.bind_directory / "compose.yaml"),
                str(self.bind_directory / f".ovlab-{self.project_name}.json"))

    def document(self, *, side_effects_performed: bool) -> dict[str, object]:
        commands = compose_commands(self)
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
            "config_command": list(commands.config_command),
            "up_command": list(commands.up_command),
            "status_command": list(commands.status_command),
            "down_command": list(commands.down_command),
            "postprocess_command": list(commands.postprocess_command),
            "side_effects_performed": side_effects_performed,
            **({"execution": self.execution} if self.execution else {}),
        }


@dataclass(frozen=True)
class ComposeCommands:
    config_command: tuple[str, ...]
    up_command: tuple[str, ...]
    status_command: tuple[str, ...]
    down_command: tuple[str, ...]
    postprocess_command: tuple[str, ...]


def compose_commands(plan: EvaluationPlan) -> ComposeCommands:
    """Derive the public command preview without touching Docker or the filesystem."""
    common = ["docker", "compose", "--env-file", plan.env_file, "--project-name", plan.project_name]
    for path in plan.compose_files:
        common.extend(("--file", path))
    common.extend(("--profile", plan.profile))
    return ComposeCommands(
        config_command=(*common, "config", "--quiet"),
        up_command=(*common, "up", "--pull", "never", "--no-build", "--exit-code-from", plan.benchmark_service),
        status_command=(*common, "ps", "--all", "--format", "json"),
        down_command=(*common, "down", "--volumes", "--remove-orphans"),
        postprocess_command=(*common, "--profile", "reporting", "run", "--rm", "--no-deps", "reporting"),
    )


class EvaluationPlanner:
    """Resolve the experiment, plugins, overrides and placement without launching jobs."""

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
    ) -> EvaluationPlan:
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
            raise EvaluationDeploymentError(f"benchmark does not support execution alias {selected_renderer!r}")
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

        project = project_name or self._project_slug(experiment_reference, profile, os.getpid())
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
            raise ValueError("Compose project name must contain only lowercase letters, digits, '_' or '-'")

        benchmark = benchmark_deploy.get("benchmark_service", "benchmark")
        return EvaluationPlan(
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
            bind_directory=self.repository_root / "deploy/compose",
        )

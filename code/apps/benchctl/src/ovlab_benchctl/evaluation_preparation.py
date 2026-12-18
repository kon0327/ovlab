"""Shared evaluation resources, integrity checks and placement for both backends."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ovlab_core.experiment_scope import ExperimentScope

from .config_bundle import ConfigBundleBuilder
from .evaluation_plan import EvaluationDeploymentError, EvaluationPlan, EvaluationPlanner
from .image_metadata import IMAGE_CONTRACT_LABEL
from .policy_plugins import with_registry
from .strict_yaml import load


def environment_value(environment: Mapping[str, str], env_file: str | Path | None, key: str) -> str | None:
    """Read host overrides first and then the first matching assignment from the env file."""
    value = environment.get(key)
    if value is None and env_file is not None and Path(env_file).is_file():
        for raw_line in Path(env_file).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            candidate_key, candidate = line.split("=", 1)
            if candidate_key.strip() == key:
                value = candidate.strip().strip("\"'")
                break
    return value


class EvaluationPreparation(EvaluationPlanner):
    """Resolve resource bindings independently of the backend's process lifecycle."""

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
            raise EvaluationDeploymentError(f"benchmark does not support execution profile {plan.renderer!r}")
        reference = plan.execution_profile or profiles.get(plan.renderer) or owner.descriptor.get("default_execution_profile")
        profile = builder.load_component(reference, "execution_profile") if reference else {}
        if profile and profile.get("provider") != str(owner.ref):
            raise EvaluationDeploymentError("execution profile belongs to a different benchmark provider")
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
            raise EvaluationDeploymentError("benchmark deployment hook differs from its registered build/image")
        return runtime, needs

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
                raise EvaluationDeploymentError("GPU execution inside Slurm requires the Apptainer engine")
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
            raise EvaluationDeploymentError(str(exc)) from exc

    def _environment_value(self, plan: EvaluationPlan, key: str) -> str | None:
        return environment_value(self.environment, getattr(plan, "env_file", None), key)

    def _bind_source(self, plan: EvaluationPlan, key: str) -> Path | None:
        value = self._environment_value(plan, key)
        if not value or "${" in value:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = plan.bind_directory / path
        return path.resolve()

    @staticmethod
    def _ensure_scoped_directory(base: Path, target: Path) -> None:
        """Make each new experiment parent writable by the reporting group."""
        if not target.is_relative_to(base):
            raise EvaluationDeploymentError(f"experiment output escapes managed root: {target}")
        current = base
        for part in target.relative_to(base).parts:
            current = current / part
            if current.is_symlink():
                raise EvaluationDeploymentError(f"experiment output cannot be a symlink: {current}")
            current.mkdir(mode=0o2770, exist_ok=True)
            if current.stat().st_uid == os.getuid():
                current.chmod(0o2770)

    def _preflight_bind_sources(self, plan: EvaluationPlan) -> None:
        runs = self._bind_source(plan, "OVLAB_RUNS_ROOT")
        if runs is None:
            raise EvaluationDeploymentError(
                "OVLAB_RUNS_ROOT must resolve to a host directory"
            )
        if not runs.exists():
            runs.mkdir(mode=0o2770, parents=True)
            runs.chmod(0o2770)
        if not runs.is_dir():
            raise EvaluationDeploymentError(f"OVLAB_RUNS_ROOT is not a directory: {runs}")
        exports = self._bind_source(plan, "OVLAB_EXPORTS_ROOT") or (runs.parent / "exports")
        if not exports.exists():
            exports.mkdir(mode=0o2770, parents=True)
            exports.chmod(0o2770)
        if not exports.is_dir():
            raise EvaluationDeploymentError(f"OVLAB_EXPORTS_ROOT is not a directory: {exports}")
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
                raise EvaluationDeploymentError(f"report output path is not a directory: {output}")

    @with_registry
    def _preflight_images(self, plan: EvaluationPlan) -> dict[str, str]:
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
                raise EvaluationDeploymentError(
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
                raise EvaluationDeploymentError(f"image {image} returned invalid OCI labels") from exc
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
            raise EvaluationDeploymentError(
                "local deployment images need rebuilding:\n"
                + "\n".join(details)
                + "\nRebuild them with:\n"
                + f"  bash deploy/scripts/build-images.sh {roles}"
            )

        return image_ids

    def prepare_modules(self, plan, bundle):
        """Freeze both module selections against the same set of inspected images."""
        images = self._preflight_images(plan)
        if images is None:
            images = {}
        metrics = self._prepare_metric_execution(plan, images, bundle=bundle)
        report = self._prepare_report_execution(plan, images)
        return images, metrics, report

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

    def _managed_checkpoint_root(self, plan: EvaluationPlan) -> Path:
        explicit = self._environment_value(plan, "OVLAB_MANAGED_CHECKPOINTS_ROOT")
        if explicit:
            path = Path(explicit).expanduser()
            if not path.is_absolute():
                path = plan.bind_directory / path
            return path.resolve()
        runs = self._bind_source(plan, "OVLAB_RUNS_ROOT")
        if runs is None:
            raise EvaluationDeploymentError("cannot derive managed checkpoint storage without OVLAB_RUNS_ROOT")
        return (runs.parent / "checkpoints/huggingface").resolve()

    def _resolve_checkpoint(self, plan: EvaluationPlan):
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
                raise EvaluationDeploymentError('workflow checkpoint binding differs from the selected immutable resource')
            snapshot = Path(workflow_path).expanduser()
            if not snapshot.is_absolute() or snapshot.is_symlink():
                raise EvaluationDeploymentError('workflow checkpoint must be an absolute regular snapshot directory')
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
                raise EvaluationDeploymentError("remote/main requires online deployment; use local/main for offline deployment")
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

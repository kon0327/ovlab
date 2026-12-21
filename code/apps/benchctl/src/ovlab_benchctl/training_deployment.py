"""Host owner for isolated dataset acquisition, training, and finalization."""

from __future__ import annotations

from contextlib import ExitStack

import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from ovlab_core.experiment_scope import ExperimentScope
from ovlab_policy_sdk.training_resume import PAUSED_EXIT_CODE, TrainingPaused, periodic_recovery_options, recovery_lock
from ovlab_policy_sdk.training_support import TrainingRunContext, append_jsonl, utc_now

from .registry import with_registry
from .datasets import DatasetRequest, DatasetStore
from .gpu_leases import lease_gpus, resolve_devices, slurm_allocation
from .image_metadata import IMAGE_CONTRACT_LABEL
from .strict_yaml import load
from ovlab_core.dataset_errors import DatasetUnavailableError
from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from .training_profiles import TrainingProfile, TrainingPlanner
from .training_runs import TrainingRunStore
from ovlab_core.artifact_identity import atomic_json, canonical_json, identity
from .versioning import repository_revision, repository_dirty
from .wandb_tracking import track_run


def _same_resume_plan(saved, requested):
    """Only placement may change. The original plan remains the worker's recovery anchor."""
    from ovlab_execution_sdk.contracts import gpu_device_list

    if canonical_json(saved) == canonical_json(requested):
        return True
    try:
        original = saved["execution"]["execution_backend"]["gpu_device"]
        execution = requested["execution"]
        backend = execution["execution_backend"]
        if len(gpu_device_list(original)) != len(gpu_device_list(backend["gpu_device"])):
            return False
        for plan in (saved, requested):
            if identity("training-execution", plan["execution"], 32) != plan["execution_plan_id"]:
                return False
    except (KeyError, TypeError, ValueError):
        return False
    restored = {**execution, "execution_backend": {**backend, "gpu_device": original}}
    return canonical_json(saved) == canonical_json({
        **requested, "execution": restored, "execution_plan_id": saved["execution_plan_id"],
    })


class TrainingDeployment:
    """The only production owner allowed to start a training container."""

    def __init__(self, repository_root: Path, *, environment=None, runner=None, job_runner=None):
        self.repository_root = repository_root.resolve()
        self.environment = dict(os.environ if environment is None else environment)
        self.runner = runner or subprocess.run
        self.job_runner = job_runner
        self.model_data_root = Path(
            self.environment.get(
                "OVLAB_MODEL_DATA_ROOT",
                self.environment.get("OVLAB_DATA_ROOT", self.repository_root.parent / "ovlab-data"),
            )
        ).expanduser().resolve()
        self.runs_root = Path(
            self.environment.get("OVLAB_RUNS_ROOT", self.model_data_root / "runs")
        ).expanduser().resolve()

    @with_registry
    def _profile(self, reference: str | Path) -> tuple[Path, TrainingProfile]:
        from .config_paths import resolve_config_path

        path = resolve_config_path(reference, self.repository_root, "experiments/training")
        if not path.is_file():
            raise TrainingRuntimeError(f"training profile does not exist: {path.resolve()}")
        from .training_ablations import load_training_profile
        return path.resolve(), load_training_profile(path.resolve(), config_root=(self.repository_root / "experiments" if path.resolve().is_relative_to(self.repository_root / "experiments") else self.repository_root / "configs"))

    def _gpu(self, devices) -> tuple[int, float]:
        values = []
        for device in resolve_devices(devices, slurm_allocation(self.environment)):
            completed = self.runner(
                ["nvidia-smi", f"--id={device}", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False,
            )
            if completed.returncode != 0 or not completed.stdout.strip().isdecimal():
                raise TrainingRuntimeError(f"cannot determine VRAM for selected GPU {device}")
            values.append(int(completed.stdout.strip()) / 1024.0)
        return len(values), min(values, default=0.0)

    def _docker_image(self, variable: str, default: str, expected_contract: str, *, plugin_role=None) -> tuple[str, str]:
        image = self.environment.get(variable, default)
        from .execution_artifacts import from_environment
        artifacts=from_environment(self.environment)
        if artifacts is not None:
            info=artifacts.inspect(image);labels,digest=info['labels'],info['id']
        else:
            completed = self.runner(
                ["docker", "image", "inspect", image, "--format", "{{json .Config.Labels}}|{{.Id}}"],
                capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                raise TrainingRuntimeError(f"required image is unavailable: {image}")
            labels_payload, digest = completed.stdout.strip().split("|", 1)
            labels = json.loads(labels_payload)
        if labels.get(IMAGE_CONTRACT_LABEL) != expected_contract:
            raise TrainingRuntimeError(
                f"image {image} has deployment contract {labels.get(IMAGE_CONTRACT_LABEL)!r}, "
                f"expected {expected_contract!r}"
            )
        if plugin_role is not None:
            from .plugin_identity import verify_plugin_image
            try:
                verify_plugin_image(labels, self.repository_root, plugin_role)
            except ValueError as exc:
                raise TrainingRuntimeError(f"image {image} differs from registered training plugin; rebuild {plugin_role}: {exc}") from exc
        return image, digest

    def _execute_job(self, request, **kwargs):
        if self.job_runner is not None:
            return self.job_runner(request, environment=self.environment, **kwargs)
        from .execution_jobs import run_job
        return run_job(request, environment=self.environment, **kwargs)

    @staticmethod
    def _container_groups(*directories: Path) -> list[str]:
        """Grant the worker the actual groups of its managed bind mounts."""
        groups = {os.getgid(), *(path.stat().st_gid for path in directories)}
        return [argument for group in sorted(groups) for argument in ("--group-add", str(group))]

    def _prepare_report_execution(self, reference, reporting_image):
        from .extensions import ExtensionCatalog
        from .module_execution import module_store_root
        from .report_execution import prepare_report_execution, validate_report_capabilities
        from .report_selection import resolve_report_selection
        offline = self.environment.get("OVLAB_OFFLINE", "false").lower() in {"1", "true", "yes"}
        catalog = ExtensionCatalog(self.repository_root, environment=self.environment, offline=offline)
        selected = resolve_report_selection(reference, self.repository_root, catalog=catalog)
        validate_report_capabilities(selected, run_categories=("train",),
            canonical_schemas=("ovlab.training-run/v1",),
            output_kinds=("html", "isolated") if ExperimentScope.from_environment(self.environment) is not None else ("html",))
        def runner(command, **kwargs):
            return self.runner(command, env=dict(self.environment), **kwargs)
        execution = prepare_report_execution(self.repository_root, selected,
            reporting_image=reporting_image,
            store_root=module_store_root(self.repository_root, environment=self.environment, runs_root=self.runs_root),
            offline=offline, runner=runner, catalog=catalog)
        return selected, execution

    @staticmethod
    def _prepare_scoped_hierarchy(base: Path, scope: ExperimentScope, category: str) -> Path:
        """Create each scoped parent with worker group access when host-owned."""
        current = base
        for part in (scope.experiment_id, category, *scope.node_parts):
            current = current / part
            if current.is_symlink():
                raise TrainingRuntimeError(f"experiment path contains a symbolic link: {current}")
            current.mkdir(exist_ok=True)
            if current.stat().st_uid == os.getuid():
                current.chmod(0o2770)
        return current

    def _prepare_base_checkpoint(self, plan: dict[str, object]) -> dict[str, object]:
        """Materialize HF blob links for an isolated, offline snapshot mount."""
        from .checkpointing import (
            CheckpointResolver, checkpoint_spec_by_id, checkpoint_spec_from_snapshot,
            default_global_cache,
        )

        execution = dict(plan["execution"])
        base_identity = plan["scientific"]["base_checkpoint"]
        base_path = Path(execution["model_host_path"])
        if base_identity.get("revision_selection") in {"local/main", "remote/main", "latest"}:
            spec = checkpoint_spec_from_snapshot(
                base_identity["resource_id"], base_identity["repository"],
                base_identity["revision"], base_path,
            )
            if spec.expected_sha256 != base_identity["aggregate_sha256"]:
                raise TrainingRuntimeError("selected latest checkpoint changed after planning")
        else:
            spec = checkpoint_spec_by_id(self.repository_root, base_identity["resource_id"])
            from .checkpointing import LatestCheckpointSelection
            if isinstance(spec, LatestCheckpointSelection):
                spec = checkpoint_spec_from_snapshot(
                    base_identity["resource_id"], base_identity["repository"],
                    base_identity["revision"], base_path,
                )
                if spec.expected_sha256 != base_identity["aggregate_sha256"]:
                    raise TrainingRuntimeError("selected checkpoint changed after planning")
        global_cache = Path(self.environment.get("OVLAB_GLOBAL_HF_CACHE", default_global_cache(self.environment)))
        resolved = CheckpointResolver(
            global_cache=global_cache,
            managed_cache=self.model_data_root / "checkpoints/huggingface",
            progress=lambda message: print(f"ovlab: checkpoint: {message}", file=sys.stderr, flush=True),
        ).resolve(spec, local_path=base_path, offline=True)
        execution.update(model_host_path=str(resolved.host_path), model_source_kind=resolved.source_kind)
        return {**plan, "execution": execution, "execution_plan_id": identity("training-execution", execution, 32)}

    def _explicit_dataset_acquisition(self, profile: TrainingProfile, dataset_image: str) -> None:
        dataset = profile.document["dataset"]
        assert isinstance(dataset, dict)
        reference = str(dataset["ref"])
        if reference.startswith("dataset-"):
            raise DatasetUnavailableError(f"immutable dataset {reference} is missing and cannot be inferred")
        provider, name = reference.split("/", 1)
        datasets_root = self.model_data_root / "datasets"
        datasets_root.mkdir(parents=True, exist_ok=True)
        command = [
            "docker", "run", "--rm", "--network", "bridge", "--read-only",
            "--user", "10001:10001", *self._container_groups(datasets_root),
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=2g,uid=10001,gid=10001,mode=0700",
            "--env", "OVLAB_MODEL_DATA_ROOT=/var/lib/ovlab/model-data",
            "--mount", f"type=bind,source={datasets_root},target=/var/lib/ovlab/model-data/datasets",
            dataset_image, "dataset", "fetch", "--source", provider, "--name", name, "--json",
        ]
        completed = self.runner(command, check=False, stdout=sys.stderr)
        if completed.returncode != 0:
            raise DatasetUnavailableError(f"explicit {provider} acquisition container failed with exit code {completed.returncode}")

    @with_registry
    def run(self, profile_reference: str | Path, *, allow_dataset_download: bool = False,
            fit_action_normalization: bool = False, interactive_progress: bool = False,
            report_config: str | None = None, resume_run: str | None = None) -> dict[str, object]:
        with ExitStack() as stack:
            return self._run(stack, profile_reference, allow_dataset_download=allow_dataset_download,
                             fit_action_normalization=fit_action_normalization, interactive_progress=interactive_progress,
                             report_config=report_config, resume_run=resume_run)

    def _run(self, stack, profile_reference, *, allow_dataset_download, fit_action_normalization,
             interactive_progress, report_config, resume_run):
        report_reference = report_config or self.environment.get("OVLAB_REPORT_CONFIG")
        if not report_reference:
            raise TrainingRuntimeError("training requires --report-config or OVLAB_REPORT_CONFIG for its separate report module")
        scope = ExperimentScope.from_environment(self.environment)
        training_root = scope.runs_root(self.runs_root, "train") if scope is not None else self.runs_root / "train"
        for directory in (
            self.model_data_root / "datasets",
            self.model_data_root / "checkpoints",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o2770)
        checkpoint_local = self.model_data_root / "checkpoints" / "local"
        checkpoint_local.mkdir(parents=True, exist_ok=True)
        if checkpoint_local.stat().st_uid == os.getuid():
            checkpoint_local.chmod(0o2770)
        (self.model_data_root / "checkpoints" / "others").mkdir(parents=True, exist_ok=True)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        if scope is not None:
            self._prepare_scoped_hierarchy(self.runs_root, scope, "train")
        else:
            training_root.mkdir(parents=True, exist_ok=True)
            training_root.chmod(0o2770)
        profile_path, profile = self._profile(profile_reference)
        from .training_profiles import with_fitted_action_normalization
        profile = with_fitted_action_normalization(profile, fit_action_normalization)
        from .training_plugins import training_image, finalizer_image
        selected_image = training_image(profile.document, self.repository_root)
        training_image, training_digest = self._docker_image(
            selected_image["image_env"], selected_image["image"],
            "offline-dataset-ro-base-ro-training-run-rw-v1",
            plugin_role=selected_image["role"],
        )
        selected_finalizer = finalizer_image(profile.document, self.repository_root)
        finalizer_image_reference, finalizer_digest = self._docker_image(
            selected_finalizer["image_env"], selected_finalizer["image"],
            "dataset-write-only-or-finalizer-v1",
            plugin_role=selected_finalizer["role"],
        )
        reporting_image, reporting_digest = self._docker_image(
            "OVLAB_REPORTING_IMAGE", "ovlab-reporting:local", "canonical-readonly-reporting-v2"
        )
        selected_report, report_execution = self._prepare_report_execution(report_reference, reporting_digest)
        datasets = DatasetStore(self.model_data_root)
        dataset_profile = profile.document.get("dataset", {})
        assert isinstance(dataset_profile, dict)
        reference = dataset_profile.get("ref")
        if reference is not None and not reference.startswith("dataset-"):
            provider, name = reference.split("/", 1)
            resolution = datasets.resolve(DatasetRequest(source=provider, name=name))
            if datasets.find_resolution(resolution.resolution_id) is None:
                if not allow_dataset_download:
                    raise DatasetUnavailableError(
                        f"dataset {reference!r} is missing; fetch it explicitly or repeat train run with --allow-dataset-download"
                    )
                from .execution_artifacts import from_environment
                if from_environment(self.environment) is not None:
                    raise DatasetUnavailableError("prepared execution requires a locally prepared dataset; acquire it on the build host")
                from .datasets import dataset_image
                acquisition = dataset_image(provider, self.repository_root)
                _, dataset_digest = self._docker_image(acquisition["image_env"], acquisition["image"],
                    "dataset-write-only-or-finalizer-v1", plugin_role=acquisition["role"])
                self._explicit_dataset_acquisition(profile, dataset_digest)
        gpu = selected_image.get("gpu", True)
        requested = profile.document.get("resources", {}).get("gpu_count", 1) if gpu else 0
        if gpu and requested == 0:
            raise TrainingRuntimeError("GPU training requires at least one device")
        gpu_locks = stack.enter_context(ExitStack())
        devices = gpu_locks.enter_context(lease_gpus(self.environment, count=requested, data_root=self.runs_root.parent))
        gpu_device = ",".join(devices) or None
        gpu_count, vram_gib = self._gpu(devices) if gpu else (0, 0.0)
        plan = TrainingPlanner(self.repository_root, self.model_data_root).plan(
            profile,
            available_gpu_count=gpu_count,
            available_vram_gib=vram_gib,
            image_identity=training_digest,
            allow_checkpoint_download=not bool(self.environment.get("OVLAB_EXECUTION_ARTIFACTS")),
        )
        from .training_quantization import check_workflow_quantizer
        check_workflow_quantizer(self.environment, plan["scientific"].get("quantizer"))
        quantizer_mounts = ()
        if selection := plan["scientific"].get("quantizer"):
            from ovlab_execution_sdk import RuntimeMount
            from .module_execution import module_store_root
            from .training_quantization import QUANTIZER_MOUNT, freeze_training_quantizer

            artifact = freeze_training_quantizer(self.repository_root, selection, module_store_root(
                self.repository_root, environment=self.environment, runs_root=self.runs_root))
            plan["execution"]["quantizer_artifact_sha256"] = artifact.sha256
            plan["execution_plan_id"] = identity("training-execution", plan["execution"], 32)
            quantizer_mounts = (RuntimeMount(str(artifact.path), QUANTIZER_MOUNT, required_files=("artifact.json",)),)
        from .execution_artifacts import from_environment
        artifacts = from_environment(self.environment)
        requested_network = plan['execution'].get('network', 'disabled')
        if requested_network not in {'disabled', 'none', 'host'}:
            raise TrainingRuntimeError('training execution network must be disabled, none or host')
        placement = {'engine': 'apptainer' if artifacts else 'docker', 'origin_image_id': training_digest,
            'artifact_catalog_sha256': artifacts.sha256 if artifacts else None,
            'network': 'host' if requested_network == 'host' else 'none',
            'gpu_device': gpu_device}
        if artifacts:
            artifact = artifacts.artifact(training_digest)
            placement['artifact'] = {'kind': artifact.kind, 'reference': artifact.reference, 'sha256': artifact.sha256}
        plan = {**plan, 'execution': {**plan['execution'], 'execution_backend': placement}}
        if self.environment.get("OVLAB_WORKFLOW_TARGET"):
            placement["target"] = json.loads(self.environment["OVLAB_WORKFLOW_TARGET"])
            plan["execution_plan_id"] = identity("training-execution", plan["execution"], 32)
        plan = self._prepare_base_checkpoint(plan)
        store = TrainingRunStore(self.model_data_root, runs_root=self.runs_root, scope=scope)
        recovery_options = periodic_recovery_options(plan)
        if resume_run is None:
            context = store.create(load(profile_path), profile.document, plan, {
                "repository_revision": repository_revision(self.repository_root) or "unavailable",
                "source_dirty": repository_dirty(self.repository_root),
                "training_image": {"reference": training_image, "digest": training_digest},
                "finalizer_image": {"reference": finalizer_image_reference, "digest": finalizer_digest},
                "gpu_count": gpu_count,
                "detected_vram_gib": vram_gib,
                "network": "disabled" if placement['network'] == 'none' else 'host',
                "execution_artifact_catalog_sha256": self.environment.get("OVLAB_EXECUTION_ARTIFACTS_SHA256"),
                "profile_source": str(profile_path),
                "fit_action_normalization_requested": fit_action_normalization,
            })
            if recovery_options is not None:
                stack.enter_context(recovery_lock(context.root, deployment=True))
        else:
            if recovery_options is None:
                raise TrainingRuntimeError("resuming a run requires a periodic checkpoint strategy")
            root = Path(store.inspect(resume_run)["host_path"])
            stack.enter_context(recovery_lock(root, deployment=True))
            saved = store.inspect(resume_run)
            if not _same_resume_plan(saved["plan"], plan):
                raise TrainingRuntimeError("cannot resume training with a different execution or scientific plan")
            provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
            if provenance.get("finalizer_image", {}).get("digest") != finalizer_digest:
                raise TrainingRuntimeError("cannot resume training with a different finalizer image")
            context = TrainingRunContext(root.name, root, saved["plan"])
            if (root / "manifest.json").is_file():
                gpu_locks.close()
                store.verify(root.name)
                return self._publish_report(context, store, scope, selected_report, report_execution,
                                            reporting_digest, report_reference)
        scientific = plan["scientific"]
        execution = plan["execution"]
        assert isinstance(scientific, dict) and isinstance(execution, dict)
        dataset_identity = scientific.get("dataset", {})
        assert isinstance(dataset_identity, dict)
        dataset_manifest = datasets.inspect(str(dataset_identity["dataset_id"])) if dataset_identity else {}
        from .training_plugins import backend_for_profile
        from .plugin_mounts import validate_runtime_mounts, docker_bind
        resources = backend_for_profile(profile.document, self.repository_root).container_resources(plan, dataset_manifest)
        if not isinstance(resources, dict) or set(resources) - {"environment", "mounts"}:
            raise TrainingRuntimeError("training plugin must return environment and read-only mounts")
        worker_environment = resources.get("environment", {})
        if not isinstance(worker_environment, dict) or any(
            not isinstance(key, str) or re.fullmatch(r"[A-Z_][A-Z0-9_]*", key) is None
            or not isinstance(value, str) or "\0" in value
            or key in {"OVLAB_EXTENSION_REGISTRY", "OVLAB_LOCAL_PROFILE", "OVLAB_ROOT", "OVLAB_TRAINING_BASE_CHECKPOINT"}
            for key, value in worker_environment.items()
        ):
            raise TrainingRuntimeError("training plugin returned invalid or reserved environment variables")
        worker_mounts = validate_runtime_mounts(resources.get("mounts", []))
        base_path = Path(str(execution["model_host_path"]))
        container_name = f"ovlab-training-{uuid.uuid4().hex[:12]}"
        # Workers derive the canonical run ID from the mounted root's basename.
        container_run_root = f"/var/lib/ovlab/training-run/{context.run_id}"
        from ovlab_execution_sdk import Artifact, LaunchRequest, RuntimeMount, RuntimeRequirements
        from .execution_jobs import bind_job
        from .plugin_mounts import validate_runtime_environment
        validate_runtime_environment(worker_environment)
        worker_mounts=tuple(RuntimeMount(row['source'],row['target'],required_files=tuple(row.get('required_files',()))) for row in worker_mounts)
        groups=tuple(sorted({os.getgid(),context.root.stat().st_gid}))
        controls={"OVLAB_TRAINING_RUNTIME":"isolated-container","HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
            "WANDB_MODE":"offline","OVLAB_PROGRESS":self.environment.get('OVLAB_PROGRESS','auto'),
            "OVLAB_TRAINING_BASE_CHECKPOINT":"/checkpoints/base"}
        from .training_pause import PAUSE_TOKEN, forward_pause
        if recovery_options is not None and self.environment.get("SLURM_JOB_ID"):
            controls[PAUSE_TOKEN] = uuid.uuid4().hex
        if interactive_progress: controls['OVLAB_TERMINAL_COLUMNS']=str(shutil.get_terminal_size((80,24)).columns or 80)
        training_request=LaunchRequest(container_name,Artifact('oci',training_digest),
            ('python','-m','ovlab_benchctl.training_worker','train','--run-root',container_run_root),
            RuntimeRequirements(gpu=gpu,temporary_exec=True,network_isolation=placement['network']=='none',environment=worker_environment,
                mounts=(RuntimeMount(str(base_path),'/checkpoints/base'),*worker_mounts,*quantizer_mounts,
                        RuntimeMount(str(context.root),container_run_root,False))),
            controls,network=placement['network'],groups=groups,scratch_memory_mb=4096,
            gpu_device=gpu_device,interactive=interactive_progress)
        receipts={}
        result_path = context.root / "result.json"
        previous_inode = result_path.stat().st_ino if result_path.is_file() else None

        def have_current_result():
            return result_path.is_file() and result_path.stat().st_ino != previous_inode

        started = utc_now() if recovery_options is not None else None
        try:
            engine,request,manager=bind_job(training_request,environment=self.environment)
            command=list(manager.engines.get(engine).compile(request).arguments)
            atomic_json(context.root / 'container-commands.json',{'training':command,'record_type':'planned'},
                        exclusive=resume_run is None,mode=0o644)
            with forward_pause(context.root, controls.get(PAUSE_TOKEN)):
                completed=self._execute_job(training_request,stdout=sys.stderr)
            gpu_locks.close()
            receipts['training']=getattr(completed,'receipt',{})
            if started is not None:
                append_jsonl(context.root / "recovery" / "segments.jsonl", {
                    "started_at": started, "finished_at": utc_now(), "exit_code": completed.returncode,
                    "execution_plan_id": plan["execution_plan_id"],
                    "requested_gpu_device": gpu_device, "gpu_device": request.gpu_device,
                    "slurm_job_id": self.environment.get("SLURM_JOB_ID"), "receipt": receipts["training"],
                })
        except BaseException as exc:
            if not have_current_result():
                store.fail(context, exc, interrupted=isinstance(exc, KeyboardInterrupt))
            raise
        if completed.returncode == PAUSED_EXIT_CODE and recovery_options is not None:
            paused = store.inspect(context.run_id)["result"]
            if not have_current_result() or paused.get("status") != "paused":
                error = TrainingRuntimeError("trainer requested continuation without recorded recovery evidence")
                store.fail(context, error)
                raise error
            raise TrainingPaused(f"saved training run {context.run_id} at step {paused['optimizer_steps']}")
        if completed.returncode != 0:
            error = TrainingRuntimeError(f"isolated trainer failed with exit code {completed.returncode}; evidence: {context.root}")
            if not have_current_result():
                store.fail(context, error)
            raise error
        checkpoints=self.model_data_root/'checkpoints'
        finalizer_request=LaunchRequest('ovlab-finalizer-'+uuid.uuid4().hex[:12],Artifact('oci',finalizer_digest),
            ('python','-m','ovlab_benchctl.training_worker','finalize','--run-root',container_run_root,
             '--model-data-root','/var/lib/ovlab/model-data'),
            RuntimeRequirements(read_only_root=True,network_isolation=True,mounts=(*quantizer_mounts,RuntimeMount(str(context.root),container_run_root,False),
                RuntimeMount(str(checkpoints),'/var/lib/ovlab/model-data/checkpoints',False))),
            groups=tuple(sorted({os.getgid(),context.root.stat().st_gid,checkpoints.stat().st_gid})),scratch_memory_mb=256)
        engine,request,manager=bind_job(finalizer_request,environment=self.environment)
        finalizer=list(manager.engines.get(engine).compile(request).arguments)
        atomic_json(context.root/'container-commands.json',{'training':command,'finalizer':finalizer,'record_type':'planned'},exclusive=False,mode=0o644)
        finalized=self._execute_job(finalizer_request,stdout=sys.stderr)
        receipts['finalizer']=getattr(finalized,'receipt',{})
        if finalized.returncode != 0:
            raise TrainingRuntimeError(f"checkpoint finalizer failed; staged training evidence remains at {context.root}")
        return self._publish_report(context, store, scope, selected_report, report_execution,
                                    reporting_digest, report_reference, receipts=receipts)

    def _publish_report(self, context, store, scope, selected_report, report_execution,
                        reporting_digest, report_reference, *, receipts=None):
        tracking = track_run("train", context.root, self.environment) if receipts is not None else None
        exports_root = Path(
            self.environment.get("OVLAB_EXPORTS_ROOT", self.model_data_root / "exports")
        ).expanduser().resolve()
        exports_root.mkdir(parents=True, exist_ok=True)
        exports_root.chmod(0o2770)
        export_node_root = scope.exports_root(exports_root, "train") if scope is not None else exports_root / "train"
        interactive_root = export_node_root / "interactive"
        if scope is not None:
            self._prepare_scoped_hierarchy(exports_root, scope, "train")
        else:
            export_node_root.mkdir(parents=True, exist_ok=True)
            export_node_root.chmod(0o2770)
        interactive_root.mkdir(exist_ok=True)
        if interactive_root.stat().st_uid == os.getuid():
            interactive_root.chmod(0o2770)
        from .report_requests import report_request
        from .execution_jobs import run_job
        report_environment={**self.environment,'OVLAB_RUNS_ROOT':str(self.runs_root),'OVLAB_EXPORTS_ROOT':str(exports_root),
            'OVLAB_MODEL_DATA_ROOT':str(self.model_data_root),'OVLAB_REPORT_SELECTION':json.dumps(selected_report.document()),
            'OVLAB_REPORT_EXECUTION':json.dumps(report_execution),'OVLAB_REPORTING_IMAGE':reporting_digest,
            'OVLAB_REPORT_CONFIG':str(report_reference)}
        request=report_request(self.repository_root,['train','report','--run',context.run_id,'--json'],
                               environment=report_environment,runner=self.runner)
        published=(self.job_runner(request,environment=report_environment,capture_output=True) if self.job_runner
                   else run_job(request,environment=report_environment,capture_output=True))
        receipt_root=export_node_root/'execution';receipt_root.mkdir(exist_ok=True)
        receipt_path = receipt_root / f"{context.run_id}.json"
        if receipts is None:
            receipts = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
        receipts['report']=getattr(published,'receipt',{})
        atomic_json(receipt_path, receipts, exclusive=False, mode=0o644)
        if published.returncode != 0:
            raise TrainingRuntimeError(
                "canonical training run and checkpoint completed, but isolated performance reporting "
                f"failed with exit code {published.returncode}; evidence: {context.root}"
            )
        inspected = store.inspect(context.run_id)
        try:
            report_result = json.loads(published.stdout).get("result")
        except (json.JSONDecodeError, AttributeError) as exc:
            raise TrainingRuntimeError("training report returned an invalid JSON result") from exc
        return {**inspected, "performance_report": report_result, **({"wandb": tracking} if tracking else {})}

"""One coordinator, independent persistent policy peers and verified rollout units."""
from __future__ import annotations

from dataclasses import dataclass, replace
import fcntl
import json
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
import re

from ovlab_core.artifact_identity import atomic_json
from ovlab_execution_sdk import Endpoint, ExecutionCompatibilityError

from .policy_plugins import with_registry


class RolloutWorkersRequired(RuntimeError):
    """A managed assembly-only invocation found unfinished units."""

    exit_code = 76


def storage_mode(environment):
    mode = environment.get("OVLAB_ROLLOUT_STORAGE", "packed" if environment.get("SLURM_JOB_ID") else "files")
    if mode not in ("packed", "files"):
        raise ExecutionCompatibilityError("OVLAB_ROLLOUT_STORAGE must be files or packed")
    return mode


def _count(environment, key, *, default=None, maximum=None):
    value = environment.get(key, default)
    if (not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,8}", value)
            or (maximum and int(value) > maximum)):
        raise ExecutionCompatibilityError(f"{key} must be a positive integer" + (f" <= {maximum}" if maximum else ""))
    return int(value)


@dataclass(frozen=True)
class RolloutLaunch:
    store: Path
    block_size: int
    endpoints: tuple[Endpoint, ...]
    devices: tuple[int, ...]

    @classmethod
    def parse(cls, environment, *, managed=None, external=None):
        """For managed peers, allocate successive ports from the policy binding."""
        if "OVLAB_ROLLOUT_WORKERS" not in environment:
            return None
        storage_mode(environment)
        count = _count(environment, "OVLAB_ROLLOUT_WORKERS", maximum=64)
        block = _count(environment, "OVLAB_ROLLOUT_BLOCK_SIZE", default="1")
        store = Path(environment.get("OVLAB_ROLLOUT_STORE", ""))
        if not store.is_absolute() or ".." in store.parts or store.is_symlink():
            raise ExecutionCompatibilityError("OVLAB_ROLLOUT_STORE must be an absolute directory without symlinks")
        peers = environment.get("OVLAB_ROLLOUT_ENDPOINTS")
        try:
            if managed is not None:
                if peers:
                    raise ValueError("managed services use the policy binding and consecutive ports")
                endpoints = tuple(replace(managed, port=managed.port+i) for i in range(count))
            elif peers:
                documents = json.loads(peers)
                if not isinstance(documents, list):
                    raise ValueError("OVLAB_ROLLOUT_ENDPOINTS must be a JSON array")
                endpoints = tuple(Endpoint(**row) for row in documents)
            elif external:
                endpoints = (external,)
            elif environment.get("OVLAB_POLICY_ENDPOINT"):
                endpoints = (Endpoint(**json.loads(environment["OVLAB_POLICY_ENDPOINT"])),)
            else:
                endpoints = ()
        except (ValueError, TypeError) as exc:
            raise ExecutionCompatibilityError(f"invalid rollout endpoints: {exc}") from exc
        if not endpoints and not peers and (store / "state.json").is_file():
            return cls(store, block, (), ())
        if (len(endpoints) != count or any(ep.transport != "tcp" or ep.host in {"0.0.0.0", "::"}
                                          or ep.protocol != "ovlab-policy-rpc/2.0.0"
                                          for ep in endpoints)):
            raise ExecutionCompatibilityError("rollouts require one persistent TCP policy endpoint per worker")
        if external and endpoints[0] != external:
            raise ExecutionCompatibilityError("first rollout endpoint must match the external policy binding")
        aliases = {"localhost", "127.0.0.1", "::1"}
        keys = {("localhost" if ep.host.lower() in aliases else ep.host.lower(), ep.port) for ep in endpoints}
        if len(keys) != count:
            raise ExecutionCompatibilityError("rollout workers require distinct policy endpoints")
        raw = environment.get("OVLAB_ROLLOUT_DEVICES", "")
        devices = raw.split(",") if raw else []
        if devices and (len(devices) != count or len(set(devices)) != count or
                        not all(re.fullmatch(r"0|[1-9][0-9]{0,5}", d) for d in devices)):
            raise ExecutionCompatibilityError("OVLAB_ROLLOUT_DEVICES must list one distinct GPU index per worker")
        return cls(store, block, endpoints, tuple(map(int, devices)))

    def check_peer_aliases(self):
        """Guard against DNS aliases pointing two workers to the same policy socket."""
        import socket
        used = set()
        for ep in self.endpoints:
            addresses = {(row[4][0], ep.port) for row in socket.getaddrinfo(
                ep.host, ep.port, type=socket.SOCK_STREAM)}
            if addresses.intersection(used):
                raise ExecutionCompatibilityError("rollout workers require distinct policy endpoints")
            used.update(addresses)

    def completed_run(self, output_root):
        """Recover exactly the published run even after a crash during reporting."""
        from ovlab_runner.artifacts.layout import run_key
        from ovlab_runner.canonical_readers import digest, read_json, sha256, verify_evaluation_run
        state = read_json(self.store / "state.json")
        receipt = read_json(self.store / "completed.json")
        run = output_root / run_key(state["run_id"])
        if (run.is_symlink() or receipt.get("run") != run.name
                or receipt.get("integrity_sha256") != sha256(run / "integrity.json")):
            raise ExecutionCompatibilityError("rollout receipt differs from the canonical run")
        manifest = verify_evaluation_run(run)
        if (manifest["status"] != "completed" or manifest.get("plan_hash") != state["plan_hash"]
                or manifest.get("rollout_units", {}).get("execution_sha256") != digest(state)):
            raise ExecutionCompatibilityError("rollout run belongs to another execution")
        return run

    def container_environment(self, runs, *, gpu):
        if not self.store.resolve().is_relative_to(runs.resolve()) or self.store.resolve() == runs.resolve():
            raise ExecutionCompatibilityError("rollout store must be under OVLAB_RUNS_ROOT")
        relative = self.store.resolve().relative_to(runs.resolve())
        return {
            "OVLAB_ROLLOUT_STORE": str(Path("/var/lib/ovlab/runs") / relative),
            "OVLAB_ROLLOUT_BLOCK_SIZE": str(self.block_size),
            "OVLAB_ROLLOUT_WORKERS": str(len(self.endpoints)),
            "OVLAB_ROLLOUT_ENDPOINTS": json.dumps([ep.document() for ep in self.endpoints]),
            "OVLAB_ROLLOUT_DEVICES": ",".join(map(str, range(len(self.endpoints)))) if gpu else "",
        }


def stable_backend(value):
    """Keep immutable artifacts and site bindings, excluding only scheduler placement."""
    try:
        backend = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ExecutionCompatibilityError("invalid backend identity") from exc
    if not isinstance(backend, dict):
        raise ExecutionCompatibilityError("invalid backend identity")
    backend.pop("scheduler_gpu", None)
    return json.dumps(backend, sort_keys=True, separators=(",", ":"))


def stable_handshake(handshake):
    """Keep live and recorded TCP identities independent of scheduler placement."""
    versions = dict(handshake["runtime_versions"])
    if backend := versions.get("deployment_execution_backend"):
        versions["deployment_execution_backend"] = stable_backend(backend)
    return {**handshake, "runtime_versions": versions}


def _bind_state(app, config, launch, prepared, *, initialize=False):
    from ovlab_core.contracts import RunId
    from ovlab_runner import FilesystemRolloutUnitStore, plan_rollout_units
    from ovlab_runner.canonical_readers import digest, read_json
    from .policy_execution_identity import policy_execution_identity

    path = launch.store / "state.json"
    plan = prepared.plan
    run = plan.run_context
    if path.exists():
        previous = read_json(path)
        run = replace(run, run_id=RunId(previous.get("run_id")),
                      created_wall_time_utc_ns=previous.get("created_wall_time_utc_ns"))
        plan = replace(plan, run_context=run)
        prepared = replace(prepared, plan=plan)
    elif not initialize or any(p.name != ".lock" for p in launch.store.iterdir()):
        raise ExecutionCompatibilityError("rollout store lacks its original execution identity")
    else:
        previous = None
    state = {
        "schema_version": "ovlab-rollout-coordinator/1.0.0",
        "run_id": str(run.run_id), "created_wall_time_utc_ns": run.created_wall_time_utc_ns,
        "output_root": str(prepared.root), "plan_hash": plan.hash, "block_size": launch.block_size,
        "policy_sha256": policy_execution_identity(app.repository_root, config, app.environment,
                                                   config_root=app.config_root),
    }
    if previous is None:
        atomic_json(path, state)
    elif previous != state:
        raise ExecutionCompatibilityError("rollout store identity differs from the selected inputs or block size")
    units = plan_rollout_units(plan, block_size=launch.block_size)
    if (launch.store / "units").is_symlink():
        raise ExecutionCompatibilityError("rollout units directory cannot be a symlink")
    store = FilesystemRolloutUnitStore(launch.store / "units", plan, execution_sha256=digest(state),
                                       storage=storage_mode(app.environment))
    return prepared, units, store, state["policy_sha256"]


def _worker_device(index, environment):
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(index)
    from ovlab_execution_sdk.contracts import gpu_device_list
    try:
        devices = gpu_device_list(visible)
    except ValueError as exc:
        raise ExecutionCompatibilityError("invalid CUDA devices in rollout allocation") from exc
    if index >= len(devices):
        raise ExecutionCompatibilityError("rollout worker GPU index exceeds available CUDA devices")
    return devices[index]


def _check_worker_placement(app, prepared, launch, local_profile):
    """Validate live placement before spawning children, never during offline assembly."""
    from .benchmark_plugins import benchmark_for_document, require_worker_placement, worker_gpu_required

    count = len(launch.endpoints)
    if not launch.devices and (count == 1 or prepared.resolved.benchmark_context is None):
        return
    owner = benchmark_for_document(prepared.resolved.scientific_config['components']['benchmark'],
                                   app.repository_root)
    if not launch.devices:
        if worker_gpu_required(app, owner, prepared.resolved, local_profile):
            raise ExecutionCompatibilityError('GPU benchmark requires a device assignment for each worker')
        return
    require_worker_placement(owner, worker_count=count, gpu=True)
    for index in launch.devices:
        _worker_device(index, app.environment)


@with_registry
def _run_worker(app, launch, config, output_root, local_profile, rank, indices):
    from .benchmark_plugins import worker_runtime

    prepared = app._prepare_evaluation(config, output_root=output_root, local_profile=local_profile)
    prepared, units, store, _ = _bind_state(app, config, launch, prepared)
    device = _worker_device(launch.devices[rank], app.environment) if launch.devices else None
    with worker_runtime(app, prepared, config, local_profile, device, worker_count=len(launch.endpoints)) as worker:
        for index in indices:
            runner = app._evaluation_runner(worker, config, endpoint=launch.endpoints[rank])
            try:
                runner.run_unit(units[index], unit_store=store)
            finally:
                runner.close()


def _spawn_worker(root, environment, *args):
    from .application import OvlabApplication
    _run_worker(OvlabApplication(root, environment=environment), *args)


def _dispatch(app, launch, config, output_root, local_profile, pending):
    ctx = multiprocessing.get_context("spawn")
    active = {}
    try:
        for rank in range(min(len(launch.endpoints), len(pending))):
            process = ctx.Process(target=_spawn_worker, name=f"ovlab-rollout-{rank}",
                args=(app.repository_root, dict(app.environment), launch, config, output_root, local_profile,
                      rank, pending[rank::len(launch.endpoints)]))
            process.start()
            active[process.sentinel] = process
        while active:
            for sentinel in wait(active):
                process = active.pop(sentinel)
                process.join()
                if process.exitcode:
                    raise ExecutionCompatibilityError(
                        f"{process.name} failed with exit code {process.exitcode}; verified units remain in {launch.store}")
    finally:
        for process in active.values():
            if process.is_alive():
                process.terminate()
        for process in active.values():
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()


def coordinate(app, launch, config, output_root, local_profile):
    from ovlab_runner import FilesystemRunArtifactStore
    from ovlab_runner.canonical_readers import read_json, sha256, verify_evaluation_run

    config = app._config_path(config)
    if backend := app.environment.get("OVLAB_EXECUTION_BACKEND"):
        app = type(app)(app.repository_root, environment={**app.environment,
            "OVLAB_EXECUTION_BACKEND": stable_backend(backend)})
    prepared = app._prepare_evaluation(config, output_root=output_root, local_profile=local_profile)
    if prepared.plan.episode_error_policy.value != "stop_run":
        raise ExecutionCompatibilityError("resumable rollouts require protocol.execution.episode_errors=stop_run")
    launch.store.mkdir(parents=True, exist_ok=True)
    fd = os.open(launch.store / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o660)
    with os.fdopen(fd, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ExecutionCompatibilityError("another rollout coordinator owns this store") from exc
        prepared, units, store, policy_sha = _bind_state(app, config, launch, prepared, initialize=True)
        run = FilesystemRunArtifactStore(prepared.root)._run_path(prepared.plan.run_context.run_id)
        marker = launch.store / "completed.json"
        if run.is_symlink() or marker.is_symlink() or (marker.exists() and not run.is_dir()):
            raise ExecutionCompatibilityError("invalid completed rollout location")
        if not run.exists():
            pending = [i for i, unit in enumerate(units) if not store.verify(unit)]
            if not pending:
                from .rollout_assembly import assemble
                assemble(prepared, store, launch, policy_sha, app.environment.get("OVLAB_ROLLOUT_POLICY_BACKEND"),
                         repository_root=app.repository_root)
            else:
                if app.environment.get("OVLAB_ROLLOUT_ASSEMBLY_ONLY") == "1":
                    raise RolloutWorkersRequired("unfinished rollout units require live policy services")
                if not launch.endpoints:
                    raise ExecutionCompatibilityError("unfinished rollout units require TCP policy endpoints")
                _check_worker_placement(app, prepared, launch, local_profile)
                launch.check_peer_aliases()
                _dispatch(app, launch, config, output_root, local_profile, pending)
                from .benchmark_plugins import worker_runtime
                device = _worker_device(launch.devices[0], app.environment) if launch.devices else None
                with worker_runtime(app, prepared, config, local_profile, device,
                                    worker_count=len(launch.endpoints)) as assembler:
                    runner = app._evaluation_runner(assembler, config, endpoint=launch.endpoints[0])
                    try:
                        runner.run_from_units(store, block_size=launch.block_size)
                    finally:
                        runner.close()
        manifest = verify_evaluation_run(run)
        if (manifest["status"] != "completed" or manifest.get("plan_hash") != prepared.plan.hash
                or manifest.get("rollout_units", {}).get("execution_sha256") != store.execution_sha256):
            raise ExecutionCompatibilityError("canonical run differs from the rollout execution")
        completed = {"run": run.name, "integrity_sha256": sha256(run / "integrity.json")}
        if not marker.exists():
            atomic_json(marker, completed)
        elif read_json(marker) != completed:
            raise ExecutionCompatibilityError("canonical run differs from the completed rollout receipt")
        return prepared

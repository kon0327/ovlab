"""Local workflow placement. Keep launch choices out of scientific documents."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from copy import deepcopy
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess

from ovlab_execution_sdk.contracts import gpu_device_list

from .execution_bindings import execution_bindings
from .schema import validate
from .strict_yaml import load
from .workflow_plan import ExperimentSpecError, _keys, _read_spec, _safe_id


def target_files(root):
    directory = root / "configs/targets"
    targets = {}
    if directory.resolve() != directory:
        raise ExperimentSpecError("target directory cannot be a symbolic link")
    for path in sorted(directory.glob("*")):
        if path.suffix not in (".yaml", ".yml", ".json"):
            continue
        if not path.is_file() or path.is_symlink() or path.stem in targets:
            raise ExperimentSpecError(f"ambiguous or unsafe target file: {path.name}")
        targets[path.stem] = path
    return targets


def resolve_target(root, reference):
    if isinstance(reference, dict):  # Already snapshotted for detach or resume.
        value = deepcopy(reference)
    else:
        path = Path(reference).expanduser()
        named = len(path.parts) == 1 and path.suffix not in {".yaml", ".yml", ".json"}
        if named:
            path = target_files(root).get(str(reference))
            if path is None:
                raise ExperimentSpecError(f"unknown run target: {reference}")
        if path.is_symlink() or not path.is_file():
            raise ExperimentSpecError(f"target must be a regular file: {path}")
        value = _read_spec(path)
        if named and isinstance(value, dict) and value.get("id") != str(reference):
            raise ExperimentSpecError("target ID must match its filename")
    required = ("schema_version", "kind", "id", "scheduler", "backend", "roles")
    _keys(value, (*required, "gpus", "local_profile", "vram"), required, "target")
    _safe_id(value["id"], "target.id")
    if value["schema_version"] != "ovlab.target/v1" or value["kind"] != "target":
        raise ExperimentSpecError("expected kind target and schema_version ovlab.target/v1")
    if value["scheduler"] != "local" or value["backend"] not in ("compose", "engines"):
        raise ExperimentSpecError("targets require scheduler local and backend compose or engines")
    roles = deepcopy(value["roles"])
    _keys(roles, ("policy", "benchmark", "training"), (), "target.roles")
    if "training" in roles:
        training = roles.pop("training")
        _keys(training, ("engine",), ("engine",), "target.roles.training")
        if training["engine"] not in ("docker", "apptainer"):
            raise ExperimentSpecError("training requires docker or apptainer")
    policy = roles.get("policy", {})
    endpoint = policy.get("endpoint") if isinstance(policy, dict) else None
    if isinstance(endpoint, dict) and endpoint.get("port") == "auto":
        if endpoint.get("host") != "127.0.0.1" or policy.get("engine") == "external":
            raise ExperimentSpecError("auto ports require a managed policy on 127.0.0.1")
        endpoint["port"] = 1  # Validate the remaining fields using the SDK.
    bindings = execution_bindings(roles)
    if value["backend"] == "engines" and not endpoint:
        raise ExperimentSpecError("engines requires a TCP policy endpoint")
    if value["backend"] == "compose" and bindings.get("benchmark", {}).get("engine", "docker") != "docker":
        raise ExperimentSpecError("Compose requires a Docker benchmark")
    if "local_profile" in value:
        if not isinstance(value["local_profile"], str):
            raise ExperimentSpecError("local_profile must be a path")
        profile = (root / Path(value["local_profile"]).expanduser()).resolve()
        validate(load(profile), str(profile), "local_profile")
        value["local_profile"] = str(profile)
    if "gpus" in value:
        pool = value["gpus"]
        if not isinstance(pool, list) or not pool or any(not isinstance(d, str) or "," in d for d in pool):
            raise ExperimentSpecError("target.gpus requires a list of GPU indices or UUIDs")
        try:
            gpu_device_list(",".join(pool))
        except ValueError as exc:
            raise ExperimentSpecError(f"invalid target.gpus: {exc}") from exc
    if "vram" in value:
        _keys(value["vram"], ("require_free_gib",), ("require_free_gib",), "target.vram")
        gib = value["vram"]["require_free_gib"]
        if "gpus" not in value or type(gib) not in (int, float) or not math.isfinite(gib) or gib <= 0:
            raise ExperimentSpecError("VRAM admission requires an explicit GPU pool and a positive require_free_gib")
    return value


def check_vram(device, minimum):
    try:
        measured = subprocess.run(
            ["nvidia-smi", f"--id={device}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        free = int(measured) / 1024
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise ExperimentSpecError(f"cannot measure free VRAM on GPU {device}") from exc
    if free < minimum:
        raise ExperimentSpecError(f"GPU {device} has {free:.3f} GiB free, requires {minimum:g} GiB")
    return free


def target_environment(target, environment, *, admit=False):
    if not target:
        return environment
    env = dict(environment)
    if env.get("SLURM_JOB_ID"):
        raise ExperimentSpecError("local targets cannot be used inside a Slurm allocation")
    if "local_profile" in target:
        env["OVLAB_LOCAL_PROFILE"] = target["local_profile"]
    if "gpus" in target:
        env["OVLAB_GPU_POOL"] = ",".join(target["gpus"])
    if "vram" in target:
        minimum = target["vram"]["require_free_gib"]
        env["OVLAB_REQUIRE_FREE_GIB"] = str(minimum)
        if admit:
            for device in target["gpus"]:
                check_vram(device, minimum)
    env["OVLAB_WORKFLOW_TARGET"] = json.dumps(target, separators=(",", ":"), sort_keys=True)
    return env


def apply_target(target, document, phase, env):
    if phase == "train":
        engine = "apptainer" if env.get("OVLAB_EXECUTION_ARTIFACTS") else "docker"
        if target["roles"].get("training", {}).get("engine", engine) != engine:
            raise ExperimentSpecError("target training engine conflicts with the configured execution artifact catalog")
        if "gpus" in target and document.get("resources", {}).get("gpu_count", 1) > len(target["gpus"]):
            raise ExperimentSpecError("training requests more GPUs than the target provides")
        return
    placement = document.get("deployment")
    if not placement:
        raise ExperimentSpecError("a run target requires an evaluation deployment profile")
    if {"execution", "backend"} & placement.keys():
        raise ExperimentSpecError("deployment.execution or deployment.backend conflicts with --target")
    placement.update(backend=target["backend"], execution={
        role: deepcopy(binding) for role, binding in target["roles"].items() if role != "training"})


@contextmanager
def endpoint_port(configuration, env, root):
    """Allocate at launch, keeping a cooperative lease while the service starts and runs."""
    endpoint = configuration["document"].get("deployment", {}).get("execution", {}).get("policy", {}).get("endpoint", {})
    if endpoint.get("port") != "auto":
        yield
        return
    count = int(env.get("OVLAB_ROLLOUT_WORKERS", "1"))
    directory = root / ".endpoint-leases"
    directory.mkdir(exist_ok=True)
    for _ in range(64):
        with ExitStack() as locks, ExitStack() as probes:
            port = 0
            try:
                for index in range(count):
                    probe = probes.enter_context(socket.socket())
                    probe.bind(("127.0.0.1", port + index))
                    if not index:
                        port = probe.getsockname()[1]
                    fd = os.open(directory / str(port + index), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o660)
                    locks.callback(os.close, fd)
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OverflowError):
                continue
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    continue
                raise
            endpoint["port"] = port
            probes.close()
            yield
            return
    raise ExperimentSpecError("cannot allocate a free range of policy ports")

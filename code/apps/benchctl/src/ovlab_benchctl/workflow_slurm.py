"""One-node Slurm chains operating on a shared checkout and runs directory."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import uuid

from ovlab_core.artifact_identity import atomic_json
from ovlab_execution_sdk.contracts import gpu_device_list
from ovlab_policy_sdk.training_resume import TrainingPaused
from ovlab_policy_sdk.training_support import append_jsonl, utc_now

from .experiment_workflow import ExperimentWorkflow
from .workflow_plan import (
    ExperimentExecutionError, ExperimentIntegrityError, ExperimentSpecError, _spec_hash,
)

_PLACEMENT = ("OVLAB_GPU_POOL", "OVLAB_GPU_DEVICE", "OVLAB_ROLLOUT_WORKERS", "OVLAB_ROLLOUT_BLOCK_SIZE")
_TERMINAL = ("completed", "failed", "stopped", "exhausted")


class WorkflowPaused(RuntimeError):
    """The segment yielded the graph without claiming a completed training checkpoint."""


def _options(args):
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", args.time)
    if not match:
        raise ExperimentSpecError("Slurm time must be HH:MM:SS")
    hours, minutes, seconds = map(int, match.groups())
    if not 0 < args.warning_seconds <= 65535 or args.warning_seconds >= hours * 3600 + minutes * 60 + seconds:
        raise ExperimentSpecError("warning must be 1–65535 seconds and shorter than the allocation")
    if args.max_segments < 1 or args.cpus_per_task < 1 or args.gpus < 0:
        raise ExperimentSpecError("expected positive segments and CPUs and nonnegative GPUs")
    options = ["--nodes=1", "--ntasks=1", f"--time={args.time}", f"--cpus-per-task={args.cpus_per_task}",
               f"--signal=B:USR1@{args.warning_seconds}"]
    if args.gpus:
        options.append(f"--gres=gpu:{args.gpus}")
    for name in ("account", "partition", "qos"):
        value = getattr(args, name)
        if value is not None:
            if not re.fullmatch(r"[a-zA-Z0-9_.-]+", value):
                raise ExperimentSpecError(f"invalid Slurm {name}")
            options.append(f"--{name}={value}")
    return options


def _command(config, directory, ordinal, after):
    command = ["sbatch", "--parsable", "--chdir=" + config["repository"], *config["options"]]
    if after:
        command.append("--dependency=afterany:" + after)
    script = "#!/bin/bash\nexec " + shlex.join([
        str(Path(config["repository"]) / "ovlab"), "slurm", "segment", str(directory), str(ordinal),
        _spec_hash(config), "--json",
    ]) + "\n"
    return command, script


def _scheduler(command, script=None):
    try:
        # Keep SBATCH_* defaults from silently replacing the dependency or signal.
        env = {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")}
        result = subprocess.run(command, input=script, text=True, capture_output=True, env=env)
    except OSError as exc:
        raise ExperimentExecutionError(f"cannot start {command[0]}: {exc}") from exc
    if result.returncode:
        raise ExperimentExecutionError(f"{command[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _enqueue(config, directory, ordinal, after=None):
    response = _scheduler(*_command(config, directory, ordinal, after))
    match = re.fullmatch(r"([1-9][0-9]*)(?:;[^;\s]+)?", response)
    if not match:
        raise ExperimentExecutionError("sbatch returned an invalid job ID")
    return {"job_id": match[1], "ordinal": ordinal}


@contextmanager
def _lock(directory, job):
    # The first allocation can start before sbatch has returned its ID to the submitter.
    with (directory / "lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.seek(0)
            if stream.read().strip() != "submit":
                raise ExperimentExecutionError("another Slurm segment is active") from exc
            fcntl.flock(stream, fcntl.LOCK_EX)
        stream.truncate(0)
        stream.write(job + "\n")
        stream.flush()
        yield


def _persist(directory, state, **changes):
    state.update(changes)
    atomic_json(directory / "state.json", state, exclusive=False, mode=0o600)


def _validate_allocation(repository, plan, environment, gpus):
    """Each training phase must fit by itself. Concurrent phases share leases."""
    from .training_plugins import training_image

    if "target" in plan:
        raise ExperimentSpecError("local targets cannot be used inside a Slurm allocation")
    pool = environment.get("OVLAB_GPU_POOL", environment.get("OVLAB_GPU_DEVICE"))
    available = gpus
    if pool is not None:
        try:
            selectors = gpu_device_list(pool)
        except ValueError as exc:
            raise ExperimentSpecError(f"invalid Slurm GPU pool: {exc}") from exc
        if len(selectors) > gpus or any(s.isdecimal() and int(s) >= gpus for s in selectors):
            raise ExperimentSpecError("GPU pool exceeds the requested Slurm allocation (--gpus)")
        available = len(selectors)
    nodes = {node["path"]: node for node in plan["nodes"]}
    for step in plan.get("pending_steps", plan["steps"]):
        if step["phase"] != "train" or step in plan.get("verified_steps", ()):
            continue
        document = nodes[step["node"]]["configuration"]["train"]["document"]
        if training_image(document, repository).get("gpu", True):
            count = document.get("resources", {}).get("gpu_count", 1)
            if count > available:
                raise ExperimentSpecError(
                    f"{step['node'] or '<root>'} training requires {count} GPUs, "
                    f"Slurm allocation and GPU pool provide {available}")


def submit(repository, args, environment):
    options = _options(args)
    workflow = ExperimentWorkflow(repository, environment=environment)
    if args.resume:
        plan = workflow.resume(args.target, dry_run=True)
        plan_digest = plan["source_plan_sha256"]
    else:
        plan = workflow.plan(args.target)
        plan_digest = _spec_hash(plan)
    if not plan["steps"]:
        raise ExperimentSpecError("cannot schedule an empty workflow")
    _validate_allocation(repository, plan, environment, args.gpus)
    data = Path(environment.get("OVLAB_DATA_ROOT", repository.parent / "ovlab-data")).expanduser().resolve()
    runs = Path(environment.get("OVLAB_RUNS_ROOT", data / "runs")).expanduser().resolve()
    exports = Path(environment.get("OVLAB_EXPORTS_ROOT", runs.parent / "exports")).expanduser().resolve()
    directory = runs / ".slurm" / uuid.uuid4().hex
    config = {
        "schema_version": "ovlab.slurm-chain/v1", "repository": str(repository), "directory": str(directory),
        "spec": plan["spec"], "plan_sha256": plan_digest, "max_segments": args.max_segments,
        "resume": plan.get("experiment_id"),
        "options": options, "environment": {
            "OVLAB_RUNS_ROOT": str(runs), "OVLAB_EXPORTS_ROOT": str(exports), "OVLAB_DATA_ROOT": str(data),
            **{name: environment[name] for name in _PLACEMENT if name in environment},
        },
    }
    command, script = _command(config, directory, 1, None)
    if args.dry_run:
        return {"config": config, "command": command, "script": script, "side_effects_performed": False}
    directory.mkdir(mode=0o700, parents=True)
    with _lock(directory, "submit"):
        atomic_json(directory / "chain.json", config)
        first = _enqueue(config, directory, 1)
        _persist(directory, {}, status="queued", expected=first, experiment_id=config["resume"])
    return {"directory": str(directory), "max_segments": args.max_segments, **first}


@contextmanager
def _signals(workflow):
    def pause(signum, frame):
        workflow.pause_signal = signal.Signals(signum).name

    previous = {}
    try:
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            previous[signum] = signal.signal(signum, pause)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def segment(repository, directory, ordinal, digest):
    job = os.environ.get("SLURM_JOB_ID", "")
    if not re.fullmatch("[1-9][0-9]*", job):
        raise ExperimentExecutionError("segment requires SLURM_JOB_ID")
    config = json.loads((directory / "chain.json").read_text())
    if (_spec_hash(config) != digest or config["directory"] != str(directory.resolve())
            or config["repository"] != str(repository) or not 1 <= ordinal <= config["max_segments"]):
        raise ExperimentIntegrityError("Slurm chain, workspace or segment does not match submission")
    environment = {k: v for k, v in os.environ.items() if k not in _PLACEMENT}
    environment.update(config["environment"])
    workflow = ExperimentWorkflow(repository, environment=environment)
    with _signals(workflow), _lock(directory, job):
        state = json.loads((directory / "state.json").read_text())
        if config["resume"] and config["resume"] != state["experiment_id"]:
            raise ExperimentIntegrityError("Slurm resume target changed")
        if state["status"] in _TERMINAL:
            return {"status": state["status"], "skipped": True}
        current = {"job_id": job, "ordinal": ordinal}
        if state["expected"] != current:
            raise ExperimentExecutionError("unexpected Slurm job or segment")
        return _execute(config, directory, state, current, workflow)


def _execute(config, directory, state, current, workflow):
    allocation = {"host": socket.gethostname(), "devices": os.environ.get("CUDA_VISIBLE_DEVICES"), **current}

    def event(kind, **fields):
        append_jsonl(directory / "segments.jsonl", {
            "at": utc_now(), "event": kind, "experiment_id": state["experiment_id"], **allocation, **fields,
        })

    def stopped():
        if (directory / "STOP").exists():
            return True
        runs = Path(config["environment"]["OVLAB_RUNS_ROOT"])
        return bool(state["experiment_id"] and (runs / state["experiment_id"] / "STOP").exists())

    successor = None

    def finish(status, reason):
        _persist(directory, state, status=status, expected=successor if status == "paused" else None)
        event("finish", status=status, reason=reason, successor=successor)
        if successor and status != "paused":
            _scheduler(["scancel", successor["job_id"]])
        return {"status": status, "experiment_id": state["experiment_id"], **current}

    if state["status"] == "running":
        event("recovery", previous=state["active"], reason="previous segment did not finish")
    event("start")
    if stopped():
        return finish("stopped", "STOP")
    try:
        if current["ordinal"] < config["max_segments"]:
            successor = _enqueue(config, directory, current["ordinal"] + 1, current["job_id"])
        _persist(directory, state, status="running", active=current, expected=successor)
        if stopped():
            return finish("stopped", "STOP")
        if workflow.pause_signal:
            raise KeyboardInterrupt
        if state["experiment_id"]:
            workflow.resume(state["experiment_id"], expected_plan_sha256=config["plan_sha256"])
        else:
            workflow.on_created = lambda instance: _persist(directory, state, experiment_id=instance)
            workflow.run(config["spec"], expected_plan_sha256=config["plan_sha256"])
    except (KeyboardInterrupt, TrainingPaused) as exc:
        if isinstance(exc, KeyboardInterrupt) and not workflow.pause_signal:
            finish("failed", "interrupt")
            raise
        if stopped():
            return finish("stopped", "STOP")
        status = "paused" if successor else "exhausted"
        finish(status, workflow.pause_signal or "training_paused")
        raise WorkflowPaused(f"Slurm segment {current['ordinal']} {status} in {directory}") from exc
    except BaseException as exc:
        finish("failed", type(exc).__name__)
        raise
    return finish("completed", "success")

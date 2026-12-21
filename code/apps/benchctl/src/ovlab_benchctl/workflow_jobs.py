"""Detached local workflows. Each supervisor owns its record until it exits."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import uuid

from ovlab_policy_sdk.training_support import utc_now
from .command_protocol import classify
from .workflow_plan import ExperimentExecutionError, ExperimentSpecError, _spec_hash, _write_json

ACTIVE = {"queued", "running"}
_JOB = re.compile(r"[0-9a-f]{32}")


def roots(root, env):
    data = Path(env.get("OVLAB_DATA_ROOT", root.parent / "ovlab-data"))
    runs = Path(env.get("OVLAB_RUNS_ROOT", data / "runs")).expanduser().resolve()
    exports = Path(env.get("OVLAB_EXPORTS_ROOT", runs.parent / "exports")).expanduser().resolve()
    return runs, exports


def _process_start(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] != "Z":
            return fields[19]
    except (OSError, IndexError):
        pass
    return None


def _owns_process(record):
    pid = record["pid"]
    if not record.get("start_ticks") or record["start_ticks"] != _process_start(pid):
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return b"ovlab_benchctl.workflow_jobs" in args and record["job_id"].encode() in args
    except OSError:
        return False


def tail(path, lines=100, limit=65536):
    if not 1 <= lines <= 2000:
        raise ExperimentSpecError("lines must be between 1 and 2000")
    if not path.is_file() or path.resolve() != path:
        return []
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - limit))
        return stream.read(limit).decode(errors="replace").splitlines()[-lines:]


def _rows(path, lines):
    for line in tail(path, lines, 262144):
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                yield row
        except ValueError:
            continue  # Concurrent append or a truncated first line.


class WorkflowJobs:
    def __init__(self, root, environment):
        self.root, self.env = Path(root).resolve(), dict(environment)
        self.runs, self.exports = roots(self.root, self.env)
        # Reporting containers scan the entire runs mount under their own UID.
        # Keep private supervisor records and logs outside that evidence tree.
        namespace = hashlib.sha256(os.fsencode(self.runs)).hexdigest()[:16]
        self.base = self.runs.parent / f".ovlab-jobs-{os.getuid()}-{namespace}"

    def directory(self, job):
        if not isinstance(job, str) or not _JOB.fullmatch(job):
            raise ExperimentSpecError("invalid job ID")
        directory = self.base / job
        if directory.resolve() != directory:
            raise ExperimentSpecError("symbolic link in job storage")
        return directory

    def status(self, job):
        path = self.directory(job) / "job.json"
        if not path.is_file() or path.is_symlink():
            raise ExperimentSpecError(f"unknown job: {job}")
        record = json.loads(path.read_bytes())
        if record["job_id"] != job:
            raise ExperimentSpecError("inconsistent job identity")
        if (record["status"] in ACTIVE and record["host"] == socket.gethostname()
                and not _owns_process(record)):
            record.update(status="lost", error="supervisor is no longer running")
        return record

    def list(self):
        rows = [self.status(p.name) for p in self.base.glob("*") if _JOB.fullmatch(p.name)
                and not p.is_symlink() and (p / "job.json").is_file()]
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)

    def logs(self, job, lines=100):
        self.status(job)
        return tail(self.directory(job) / "job.log", lines)

    def cancel(self, job):
        row = self.status(job)
        if row["status"] not in ACTIVE:
            return row
        if row["host"] != socket.gethostname() or not hasattr(signal, "pidfd_send_signal"):
            raise ExperimentExecutionError("cancel on the supervisor's Linux host with pidfd support")
        try:
            # pidfd_send_signal also accepts an open proc directory. Some Python
            # builds provide the signal API without the pidfd_open wrapper.
            fd = os.open(f"/proc/{row['pid']}", os.O_DIRECTORY | os.O_RDONLY)
            try:
                # The pidfd stays bound to this process even if the PID is recycled.
                if not _owns_process(row):
                    raise ExperimentExecutionError("job supervisor identity changed")
                signal.pidfd_send_signal(fd, signal.SIGINT)
            finally:
                os.close(fd)
        except (FileNotFoundError, ProcessLookupError):
            return self.status(job)
        return {**row, "status": "cancelling"}

    def progress(self, job):
        row = self.status(job)
        output = {"job": row, "events": [], "steps": [], "log": self.logs(job)}
        if not row.get("experiment_id"):
            return output
        from ovlab_core.experiment_scope import ExperimentScope
        instance = ExperimentScope(row["experiment_id"]).experiment_id
        root = self.runs / instance
        manifest = root / ".experiment"
        if manifest.resolve() != manifest or not manifest.is_dir():
            return output
        from .workflow_resume import _read
        plan = _read(manifest / "plan.json")
        result = _read(manifest / "result.json")
        output["events"] = list(_rows(manifest / "events.jsonl", 100))
        output["report"] = (self.exports / instance / "index.html").is_file()
        for step in plan["steps"]:
            node, phase = step["node"], step["phase"]
            scope = ExperimentScope(instance, tuple(node.split("/")) if node else ())
            parent = scope.runs_root(self.runs, phase)
            saved = result["nodes"].get(node, {}).get(phase, {})
            item = {**step, "run_id": saved.get("run_id")}
            if parent.resolve() == parent and parent.is_dir():
                # Interrupted attempts may remain beside the current run.
                marker = "manifest.started.json" if phase == "evaluate" else "metrics.jsonl"
                files = [p for p in parent.glob("*/" + marker) if p.resolve() == p and
                         (not item["run_id"] or p.parent.name == item["run_id"])]
                if files:
                    latest = max(files, key=lambda p: p.stat().st_mtime_ns)
                    if phase == "evaluate":
                        item["episodes"] = sum(1 for path in latest.parent.glob("tasks/*/episodes/*/metadata.json")
                                               if path.resolve() == path)
                    else:
                        item["loss"] = [r["training_loss"] for r in _rows(latest, 200)
                                        if isinstance(r.get("training_loss"), (float, int)) and math.isfinite(r["training_loss"])]
            output["steps"].append(item)
        return output

    def start(self, plan, *, resume=False, studio=False, document=None):
        if not plan["steps"]:
            raise ExperimentSpecError("workflow has no executable phases")
        from .workflow_targets import target_environment
        target_environment(plan.get("target"), self.env, admit=bool(plan.get("pending_steps", plan["steps"])))
        job = uuid.uuid4().hex
        directory = self.directory(job)
        self.base.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.base.stat().st_uid != os.getuid() or self.base.stat().st_mode & 0o077:
            raise ExperimentExecutionError("workflow job storage must be private")
        # Inherit the directory lock for the supervisor lifetime across server restarts.
        lock = os.open(self.base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if studio:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ExperimentExecutionError("a Studio job is already running") from exc
            directory.mkdir(mode=0o700)
            if document is not None:
                if _spec_hash(document) != plan["spec_hash"]:
                    raise ExperimentSpecError("workflow changed after planning")
                path = directory / "workflow.json"
                _write_json(path, document)
                plan = {**plan, "spec": str(path)}
            request = {"root": str(self.root), "studio": studio, "id": plan["id"],
                       "spec": plan["spec"], "resume": plan.get("experiment_id") if resume else None,
                       "target": plan.get("target"), "digest": plan["source_plan_sha256"] if resume else _spec_hash(plan)}
            _write_json(directory / "request.json", request)
            ready, notify = os.pipe()
            try:
                with (directory / "job.log").open("xb") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-u", "-m", "ovlab_benchctl.workflow_jobs", job, str(self.root), str(notify)],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=self.env,
                        start_new_session=True, pass_fds=(lock, notify))
            except BaseException:
                os.close(ready)
                raise
            finally:
                os.close(notify)
            threading.Thread(target=process.wait, daemon=True).start()
            with os.fdopen(ready, "rb") as stream:
                if not stream.read(1):
                    raise ExperimentExecutionError(f"supervisor failed to start, see {directory / 'job.log'}")
            return self.status(job)
        finally:
            os.close(lock)


def supervise(job, root, notify):
    from .cli_commands.shared import interruptible
    from .experiment_workflow import ExperimentWorkflow
    jobs = WorkflowJobs(root, os.environ)
    directory = jobs.directory(job)
    request = json.loads((directory / "request.json").read_bytes())
    pid = os.getpid()
    row = {"schema_version": "ovlab.job/v1", "job_id": job, "id": request["id"],
           "root": str(jobs.root), "registry": jobs.env.get("OVLAB_EXTENSION_REGISTRY"),
           "host": socket.gethostname(), "pid": pid, "start_ticks": _process_start(pid),
           "created_at": utc_now(), "studio": request["studio"], "status": "queued", "exit_code": None}

    def update(**values):
        row.update(values)
        _write_json(directory / "job.json", row)

    def created(instance):
        update(status="running", experiment_id=instance, runs_root=str(jobs.runs / instance),
               exports_root=str(jobs.exports / instance))

    code = 0
    try:
        with interruptible():
            update()
            os.write(int(notify), b"1")
            os.close(int(notify))
            workflow = ExperimentWorkflow(root, environment=jobs.env, target=request["target"])
            workflow.on_created = created
            if request["resume"]:
                created(request["resume"])
                workflow.resume(request["resume"], expected_plan_sha256=request["digest"])
            else:
                workflow.run(request["spec"], expected_plan_sha256=request["digest"])
        row["status"] = "completed"
    except (KeyboardInterrupt, Exception) as exc:
        code, reason = classify(exc)
        row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   error=str(exc) or reason)
        print(row["error"], file=sys.stderr)
    update(exit_code=code, finished_at=utc_now())
    return code


if __name__ == "__main__":
    raise SystemExit(supervise(*sys.argv[1:]))

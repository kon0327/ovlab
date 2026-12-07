"""Owned service/batch lifecycle shared by execution adapters, without Compose."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
import json
import signal
import subprocess
import time
import uuid

from ovlab_execution_sdk import ExecutionCompatibilityError
from .execution_engines import ExecutionEngines


def engine_environment(engine_name, base, extra):
    values = dict(base)
    if engine_name == 'apptainer':
        values = {key: value for key, value in values.items()
                  if not key.startswith(('APPTAINER_', 'APPTAINERENV_', 'SINGULARITY_', 'SINGULARITYENV_'))}
    values.update(extra)
    return values


@dataclass
class ManagedJob:
    engine_name: str
    engine: object
    request: object
    process: object
    command: object
    started_ns: int
    finished_ns: int | None = None

    def wait(self, *, timeout=None):
        code = self.process.wait(timeout=timeout)
        self.finished_ns = time.time_ns()
        return code

    def receipt(self):
        artifact = self.request.artifact
        return {'engine': self.engine_name, 'ownership': 'ovlab', 'name': self.request.name,
                'owner_token': self.request.owner_token, 'exit_code': self.process.poll(),
                'started_ns': self.started_ns, 'finished_ns': self.finished_ns,
                'artifact': {'kind': artifact.kind, 'reference': artifact.reference, 'sha256': artifact.sha256},
                'artifact_runtime': dict(self.command.artifact_identity),
                'placement': json.loads(self.request.environment['OVLAB_EXECUTION_BACKEND'])
                    if 'OVLAB_EXECUTION_BACKEND' in self.request.environment else None,
                'network': self.request.network, 'gpu': self.request.requirements.gpu,
                'gpu_device': self.request.gpu_device,
                'mounts': [{'source': m.source, 'target': m.target, 'read_only': m.read_only}
                           for m in self.request.requirements.mounts],
                'environment_keys': sorted({*self.request.environment, *self.request.requirements.environment})}


def _terminate(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


class ManagedJobs:
    def __init__(self, *, engines=None, environment=None, popen=subprocess.Popen, runner=subprocess.run):
        self.engines = engines or ExecutionEngines()
        self.environment = dict(os.environ if environment is None else environment)
        self.popen, self.runner = popen, runner

    @contextmanager
    def start(self, engine_name, request, *, stdout=None, stderr=None):
        token = uuid.uuid4().hex
        request = replace(request, name=request.name + '-' + token[:12], owner_token=token)
        engine = self.engines.get(engine_name)
        command = engine.compile(request)
        if not engine.available():
            raise ExecutionCompatibilityError(f'execution engine {engine_name} is unavailable')
        if hasattr(engine, 'verify_artifact'):
            engine.verify_artifact(request.artifact)
        if hasattr(engine, 'verify_runtime'):
            engine.verify_runtime(request)
        from .site_execution import verify_site_mounts
        provenance = json.loads(request.environment.get('OVLAB_EXECUTION_BACKEND', '{}'))
        verify_site_mounts(provenance.get('site'))
        for mount in request.requirements.mounts:
            from pathlib import Path
            source = Path(mount.source)
            if not source.exists() or any(not (source / name).is_file() or
                    not (source / name).resolve().is_relative_to(source.resolve()) for name in mount.required_files):
                raise ExecutionCompatibilityError(f'required execution resource is missing: {source}')
        values = engine_environment(engine_name, self.environment, command.environment)
        process = self.popen(command.arguments, env=values, start_new_session=True, stdout=stdout, stderr=stderr, text=True)
        job = ManagedJob(engine_name, engine, request, process, command, time.time_ns())
        try:
            yield job
        finally:
            try:
                if hasattr(engine, 'cleanup'):
                    engine.cleanup(request, environment=values, runner=self.runner)
            finally:
                _terminate(process)
                job.finished_ns = time.time_ns()
                if hasattr(engine, 'verify_artifact'):
                    engine.verify_artifact(request.artifact)
                verify_site_mounts(provenance.get('site'))

    def run(self, engine_name, request, *, stdout=None, stderr=None, timeout=None):
        captured = {}
        with self.start(engine_name, request, stdout=stdout, stderr=stderr) as job:
            if stdout == subprocess.PIPE or stderr == subprocess.PIPE:
                output, errors = job.process.communicate(timeout=timeout)
                if output is not None: captured['stdout'] = output
                if errors is not None: captured['stderr'] = errors
            else:
                job.wait(timeout=timeout)
        return {**job.receipt(), **captured}

    @staticmethod
    def ready(job, endpoint, *, timeout=900):
        from .execution_backend import check_endpoint
        deadline = time.monotonic() + timeout
        while True:
            if job.process.poll() is not None:
                raise ExecutionCompatibilityError(f'{job.engine_name} service exited before readiness: {job.process.returncode}')
            try:
                check_endpoint(endpoint)
                return
            except (OSError, RuntimeError) as exc:
                if time.monotonic() >= deadline:
                    raise ExecutionCompatibilityError('managed service readiness timed out') from exc
                time.sleep(.1)

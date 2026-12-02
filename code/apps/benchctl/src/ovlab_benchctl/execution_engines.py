"""Execution engines compile neutral requests; they never inspect model types."""
from dataclasses import dataclass
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from types import MappingProxyType

from ovlab_execution_sdk import EngineCapabilities, ExecutionCompatibilityError, negotiate


@dataclass(frozen=True)
class EngineCommand:
    arguments: tuple[str, ...]
    environment: object
    artifact_identity: dict


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


class DockerEngine:
    capabilities = EngineCapabilities('docker', ('oci',), True, True, True)

    def compile(self, request):
        negotiate(request.requirements, self.capabilities, artifact=request.artifact, endpoint=request.endpoint)
        reference = request.artifact.reference
        if (not re.fullmatch(r'(?:sha256:[0-9a-f]{64}|[^@\s]+@sha256:[0-9a-f]{64})', reference)
                or (request.artifact.sha256 is not None and not reference.endswith(request.artifact.sha256))):
            raise ExecutionCompatibilityError('Docker launch requires a resolved immutable image ID or digest')
        command = ['docker', 'run', '--rm', '--pull=never', '--name', request.name,
                   '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
                   '--network', request.network, '--user', '10001:10001',
                   '--tmpfs', '/tmp:rw,nosuid,nodev,size=512m,uid=10001,gid=10001,mode=0700']
        if request.requirements.gpu:
            command += ['--gpus', 'all']
        for mount in request.requirements.mounts:
            from .plugin_mounts import docker_bind
            binding = docker_bind(mount.source, mount.target)
            if not mount.read_only:
                binding = binding.removesuffix(',readonly')
            command += ['--mount', binding]
        for key, value in sorted({**request.requirements.environment, **request.environment}.items()):
            command += ['--env', f'{key}={value}']
        command += ['--entrypoint', request.command[0], request.artifact.reference, *request.command[1:]]
        return EngineCommand(tuple(command), MappingProxyType({}),
                             {'kind': 'oci', 'reference': request.artifact.reference})

    def available(self):
        return shutil.which('docker') is not None


class ApptainerEngine:
    # Host networking is deliberate: --net needs additional privileges and must
    # not be advertised as an available isolation guarantee on arbitrary HPCs.
    capabilities = EngineCapabilities('apptainer', ('sif',), True, False, True)

    def __init__(self, executable='apptainer'):
        if executable not in {'apptainer', 'singularity'} and not Path(executable).is_absolute():
            raise ValueError('Apptainer executable must be apptainer, singularity or an absolute path')
        self.executable = executable

    def compile(self, request):
        negotiate(request.requirements, self.capabilities, artifact=request.artifact, endpoint=request.endpoint)
        if request.network != 'host':
            raise ExecutionCompatibilityError('Apptainer host networking must be selected explicitly')
        path = Path(request.artifact.reference)
        if not path.is_absolute() or not request.artifact.sha256:
            raise ExecutionCompatibilityError('Apptainer requires an absolute SIF path and its sha256')
        command = [self.executable, 'exec', '--cleanenv', '--containall', '--no-home', '--no-eval',
                   '--no-mount', 'hostfs,cwd,bind-paths', '--pwd', '/opt/ovlab']
        if request.requirements.gpu:
            command.append('--nv')
        for mount in request.requirements.mounts:
            if any(char in mount.source + mount.target for char in ',:'):
                raise ExecutionCompatibilityError('Apptainer bind paths cannot contain comma or colon')
            command += ['--bind', f'{mount.source}:{mount.target}:{"ro" if mount.read_only else "rw"}']
        command += [str(path), *request.command]
        prefix = 'SINGULARITYENV_' if Path(self.executable).name == 'singularity' else 'APPTAINERENV_'
        environment = {f'{prefix}{key}': value for key, value in
                       {**request.requirements.environment, **request.environment}.items()}
        return EngineCommand(tuple(command), MappingProxyType(environment),
                             {'kind': 'sif', 'path': str(path), 'sha256': request.artifact.sha256})

    def verify_artifact(self, artifact):
        path = Path(artifact.reference)
        if not path.is_file() or path.is_symlink() or _digest(path) != artifact.sha256:
            raise ExecutionCompatibilityError('SIF artifact is missing or differs from its pinned sha256')

    def inspect_labels(self, artifact, *, runner=subprocess.run):
        values = {key: value for key, value in os.environ.items()
                  if not key.startswith(('APPTAINER_', 'APPTAINERENV_', 'SINGULARITY_', 'SINGULARITYENV_'))}
        result = runner([self.executable, 'inspect', '--json', artifact.reference], env=values,
                        text=True, capture_output=True, check=False)
        try:
            labels = json.loads(result.stdout)['data']['attributes']['labels']
            if result.returncode != 0 or not isinstance(labels, dict):
                raise ValueError('missing labels')
            return labels
        except (KeyError, TypeError, ValueError) as exc:
            raise ExecutionCompatibilityError('cannot read SIF build metadata with Apptainer inspect') from exc

    def available(self):
        return shutil.which(self.executable) is not None


class ExecutionEngines:
    """Explicit engine registry; injected implementations use the same contract."""
    def __init__(self):
        self._engines = {'docker': DockerEngine(), 'apptainer': ApptainerEngine()}

    def register(self, name, engine):
        if name in self._engines:
            raise ValueError(f'execution engine {name} is already registered')
        self._engines[name] = engine

    def get(self, name):
        try:
            return self._engines[name]
        except KeyError as exc:
            raise ExecutionCompatibilityError(f'unknown execution engine: {name}') from exc

    def run(self, name, request, *, environment=None, runner=subprocess.run):
        engine = self.get(name)
        command = engine.compile(request)
        if not engine.available():
            raise ExecutionCompatibilityError(f'execution engine {name} is unavailable')
        if hasattr(engine, 'verify_artifact'):
            engine.verify_artifact(request.artifact)
        values = dict(os.environ if environment is None else environment)
        if name == 'apptainer':
            values = {key: value for key, value in values.items()
                      if not key.startswith(('APPTAINER_', 'APPTAINERENV_', 'SINGULARITY_', 'SINGULARITYENV_'))}
        values.update(command.environment)
        result = runner(command.arguments, env=values, text=True, check=False)
        if hasattr(engine, 'verify_artifact'):
            engine.verify_artifact(request.artifact)
        return result

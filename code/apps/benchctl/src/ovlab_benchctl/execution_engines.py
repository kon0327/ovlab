"""Execution engines compile neutral requests; they never inspect model types."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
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


def _runtime_environment(request):
    values = {**request.requirements.environment, **request.environment}
    if request.gpu_device is not None:
        for key in ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES'):
            if key in values:
                raise ExecutionCompatibilityError(f'GPU binding overlaps {key}')
    return values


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
                   '--label', f'io.github.ovlab.execution-owner={request.owner_token}',
                   '--tmpfs', f'/tmp:rw,{"exec" if request.requirements.temporary_exec else "noexec"},nosuid,nodev,'
                   f'size={request.scratch_memory_mb}m,uid=10001,gid=10001,mode=0700']
        if request.requirements.gpu:
            devices = f'device={request.gpu_device}' if request.gpu_device is not None else 'all'
            # Docker parses this argument as CSV. Keep a multi-GPU list in one field.
            command += ['--gpus', f'"{devices}"' if ',' in devices else devices]
            if request.gpu_device and "," in request.gpu_device:
                # Reserve private IPC space for inter-rank transfers. Docker's
                # 64 MiB default can exhaust /dev/shm during NCCL initialization.
                command += ["--shm-size", f"{256 * len(request.gpu_device.split(','))}m"]
        if request.interactive:
            command.append('--tty')
        for group in request.groups:
            command += ['--group-add', str(group)]
        for mount in request.requirements.mounts:
            from .plugin_mounts import docker_bind
            binding = docker_bind(mount.source, mount.target)
            if not mount.read_only:
                binding = binding.removesuffix(',readonly')
            command += ['--mount', binding]
        for key, value in sorted(_runtime_environment(request).items()):
            command += ['--env', f'{key}={value}']
        command += ['--entrypoint', request.command[0], request.artifact.reference, *request.command[1:]]
        return EngineCommand(tuple(command), MappingProxyType({}),
                             {'kind': 'oci', 'reference': request.artifact.reference})

    def cleanup(self, request, *, environment, runner=subprocess.run):
        result = runner(['docker', 'inspect', '--format', '{{json .Config.Labels}}', request.name],
                        env=environment, text=True, capture_output=True, check=False)
        if result.returncode:
            listed = runner(['docker', 'ps', '--all', '--filter', f'name=^/{request.name}$', '--format', '{{.ID}}'],
                            env=environment, text=True, capture_output=True, check=False)
            if listed.returncode or listed.stdout.strip():
                raise ExecutionCompatibilityError('cannot confirm managed Docker container cleanup')
            return
        try:
            labels = json.loads(result.stdout)
        except (ValueError, TypeError) as exc:
            raise ExecutionCompatibilityError('cannot verify managed container ownership during cleanup') from exc
        if not isinstance(labels, dict) or labels.get('io.github.ovlab.execution-owner') != request.owner_token:
            raise ExecutionCompatibilityError('refusing to clean up a container owned by another execution')
        stopped = runner(['docker', 'stop', '--time', '10', request.name], env=environment,
                         text=True, capture_output=True, check=False)
        removed = runner(['docker', 'rm', '--force', request.name], env=environment,
                         text=True, capture_output=True, check=False)
        if removed.returncode:
            # --rm may have removed it between stop and rm. Inspect its actual state.
            exists = runner(['docker', 'inspect', request.name], env=environment,
                            text=True, capture_output=True, check=False)
            if exists.returncode == 0:
                raise ExecutionCompatibilityError('managed Docker container cleanup failed')
            absent = runner(['docker', 'ps', '--all', '--filter', f'name=^/{request.name}$', '--format', '{{.ID}}'],
                            env=environment, text=True, capture_output=True, check=False)
            if absent.returncode or absent.stdout.strip():
                raise ExecutionCompatibilityError('cannot confirm managed Docker container cleanup')

    def available(self):
        return shutil.which('docker') is not None


def wsl_gpu_runtime():
    import platform
    return 'microsoft' in platform.release().lower() and Path('/dev/dxg').exists()


class ApptainerEngine:
    # ``none`` uses a private network namespace, checked on the actual host.
    # No bridge/CNI setup or privileged network fallback is permitted.
    capabilities = EngineCapabilities('apptainer', ('sif',), True, True, True)

    def __init__(self, executable='apptainer'):
        if executable not in {'apptainer', 'singularity'} and not Path(executable).is_absolute():
            raise ValueError('Apptainer executable must be apptainer, singularity or an absolute path')
        self.executable = executable

    def capabilities_for(self, requirements):
        if requirements.gpu and wsl_gpu_runtime():
            # nvidia-container-cli requires a private writable root overlay.
            return replace(self.capabilities, read_only_root=False)
        return self.capabilities

    def verify_runtime(self, request):
        if request.requirements.gpu and wsl_gpu_runtime() and shutil.which('nvidia-container-cli') is None:
            raise ExecutionCompatibilityError('WSL GPU execution requires nvidia-container-cli')
        if request.network == 'none':
            try:
                result = subprocess.run(['unshare', '--user', '--map-root-user', '--net', 'true'],
                                        capture_output=True, text=True, check=False)
            except OSError as exc:
                raise ExecutionCompatibilityError('Apptainer network isolation requires unprivileged user/network namespaces') from exc
            if result.returncode:
                raise ExecutionCompatibilityError('host does not permit the required Apptainer network namespace')

    def compile(self, request):
        negotiate(request.requirements, self.capabilities_for(request.requirements), artifact=request.artifact, endpoint=request.endpoint)
        if request.network not in {'host', 'none'}:
            raise ExecutionCompatibilityError('Apptainer supports explicit host or isolated none networking')
        path = Path(request.artifact.reference)
        if not path.is_absolute() or not request.artifact.sha256:
            raise ExecutionCompatibilityError('Apptainer requires an absolute SIF path and its sha256')
        command = [self.executable, 'exec', '--cleanenv', '--containall', '--no-home', '--no-eval',
                   '--no-mount', 'hostfs,cwd,bind-paths', '--pwd', '/opt/ovlab']
        if request.network == 'none':
            command += ['--net', '--network', 'none']
        nvccli = request.requirements.gpu and wsl_gpu_runtime()
        if request.requirements.gpu:
            command.append('--nv')
            if nvccli:
                command.append('--nvccli')
        for mount in request.requirements.mounts:
            if any(char in mount.source + mount.target for char in ',:'):
                raise ExecutionCompatibilityError('Apptainer bind paths cannot contain comma or colon')
            command += ['--bind', f'{mount.source}:{mount.target}:{"ro" if mount.read_only else "rw"}']
        command += [str(path), *request.command]
        prefix = 'SINGULARITYENV_' if Path(self.executable).name == 'singularity' else 'APPTAINERENV_'
        selected_environment = _runtime_environment(request)
        if request.gpu_device is not None:
            devices = request.gpu_device.split(',')
            selected_environment['CUDA_VISIBLE_DEVICES'] = ','.join(
                str(index) if nvccli and device.isdecimal() else device for index, device in enumerate(devices)
            )
        environment = {f'{prefix}{key}': value for key, value in selected_environment.items()}
        if nvccli:
            visible = request.gpu_device or selected_environment.get('NVIDIA_VISIBLE_DEVICES', 'all')
            environment['NVIDIA_VISIBLE_DEVICES'] = visible
            environment[f'{prefix}NVIDIA_VISIBLE_DEVICES'] = visible
            environment['NVIDIA_DRIVER_CAPABILITIES'] = selected_environment.get('NVIDIA_DRIVER_CAPABILITIES','compute,utility')
        return EngineCommand(tuple(command), MappingProxyType(environment),
                             {'kind': 'sif', 'path': str(path), 'sha256': request.artifact.sha256,
                              'root_mode': 'private-writable-overlay' if nvccli else 'read-only'})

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
    def __init__(self, *, apptainer_executable='apptainer'):
        self._engines = {'docker': DockerEngine(), 'apptainer': ApptainerEngine(apptainer_executable)}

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
        values = dict(os.environ if environment is None else environment)
        with verified_command(name, engine, request, values) as command:
            if name == 'apptainer':
                values = {key: value for key, value in values.items()
                          if not key.startswith(('APPTAINER_', 'APPTAINERENV_', 'SINGULARITY_', 'SINGULARITYENV_'))}
            values.update(command.environment)
            return runner(command.arguments, env=values, text=True, check=False)


@contextmanager
def verified_command(name, engine, request, environment):
    """Keep provenance tied to the submitted artifact even when the runtime path is local."""
    command = engine.compile(request)
    if not engine.available():
        raise ExecutionCompatibilityError(f'execution engine {name} is unavailable')
    artifact = request.artifact
    check_source = None
    if isinstance(engine, ApptainerEngine) and environment.get('OVLAB_SIF_CACHE'):
        from .sif_staging import stage_sif
        artifact, check_source = stage_sif(request, environment)
        command = engine.compile(replace(request, artifact=artifact))
    if hasattr(engine, 'verify_artifact'):
        engine.verify_artifact(artifact)
    if check_source:
        check_source()
    if hasattr(engine, 'verify_runtime'):
        engine.verify_runtime(request)
    try:
        yield command
    finally:
        if hasattr(engine, 'verify_artifact'):
            engine.verify_artifact(artifact)
        if check_source:
            check_source()

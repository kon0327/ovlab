"""Immutable requirements describe needs; bindings/engines decide placement."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re
import uuid
from types import MappingProxyType


def gpu_device_list(value: str) -> tuple[str, ...]:
    """Parse an ordered set of explicit GPU indices or UUIDs."""
    devices = tuple(value.split(',')) if isinstance(value, str) else ()
    if (not devices or any(not re.fullmatch(r'(?:[0-9]+|GPU-[a-fA-F0-9-]+)', device) for device in devices)
            or len({int(device) if device.isdecimal() else device.lower() for device in devices}) != len(devices)):
        raise ValueError('GPU devices must be a comma-separated list of unique indices or GPU UUIDs')
    return devices


class ExecutionCompatibilityError(ValueError):
    """The selected engine cannot satisfy a declared requirement."""


def _text(value, label):
    if not isinstance(value, str) or not value or '\0' in value:
        raise ValueError(f'{label} must be a non-empty literal string')


def _environment(values):
    if not isinstance(values, Mapping) or any(
        not isinstance(k, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k)
        or not isinstance(v, str) or '\0' in v for k, v in values.items()
    ):
        raise ValueError('environment must contain literal string names/values')
    return MappingProxyType(dict(values))


@dataclass(frozen=True, slots=True)
class Artifact:
    kind: str
    reference: str
    sha256: str | None = None

    def __post_init__(self):
        if self.kind not in {'oci', 'sif', 'local'}:
            raise ValueError('artifact kind must be oci, sif or local')
        _text(self.reference, 'artifact reference')
        if self.reference.startswith('-'):
            raise ValueError('artifact reference cannot be an option')
        if self.sha256 is not None and (not isinstance(self.sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', self.sha256)):
            raise ValueError('artifact sha256 must contain 64 lowercase hex characters')


@dataclass(frozen=True, slots=True)
class Endpoint:
    transport: str
    host: str | None = None
    port: int | None = None
    path: str | None = None
    protocol: str = 'ovlab-policy-rpc/2.0.0'

    def __post_init__(self):
        _text(self.protocol, 'endpoint protocol')
        if self.transport == 'tcp':
            if (not isinstance(self.host, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]+', self.host)
                    or type(self.port) is not int or not 1 <= self.port <= 65535 or self.path is not None):
                raise ValueError('TCP endpoint requires a literal host and port in 1..65535')
        elif self.transport == 'unix':
            if (not isinstance(self.path, str) or not self.path.startswith('/') or '\0' in self.path
                    or '..' in PurePosixPath(self.path).parts or self.host is not None or self.port is not None):
                raise ValueError('Unix endpoint requires an absolute socket path')
        else:
            raise ValueError('endpoint transport must be tcp or unix')

    def document(self):
        return {'transport': self.transport, 'protocol': self.protocol,
                **({'host': self.host, 'port': self.port} if self.transport == 'tcp' else {'path': self.path})}


@dataclass(frozen=True, slots=True)
class RuntimeMount:
    source: str
    target: str
    read_only: bool = True
    required_files: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ('source', 'target'):
            value = getattr(self, name)
            _text(value, f'mount {name}')
            path = PurePosixPath(value)
            if not path.is_absolute() or '..' in path.parts or '\\' in value:
                raise ValueError('mount paths must be absolute and bounded')
        if self.target == '/' or type(self.read_only) is not bool:
            raise ValueError('mount target cannot be root; read_only must be boolean')
        required = tuple(self.required_files)
        if any(not isinstance(value, str) or not value or PurePosixPath(value).is_absolute()
               or '..' in PurePosixPath(value).parts or '\\' in value or '\0' in value for value in required):
            raise ValueError('required files must remain within their mount')
        object.__setattr__(self, 'required_files', required)


@dataclass(frozen=True, slots=True)
class RuntimeRequirements:
    """Public plugin needs, with no container/orchestrator configuration."""
    gpu: bool = False
    network_isolation: bool = False
    read_only_root: bool = False
    environment: Mapping[str, str] = field(default_factory=dict)
    mounts: tuple[RuntimeMount, ...] = ()
    transports: tuple[str, ...] = ('unix', 'tcp')
    temporary_exec: bool = False

    def __post_init__(self):
        if any(type(getattr(self, name)) is not bool for name in ('gpu', 'network_isolation', 'read_only_root', 'temporary_exec')):
            raise ValueError('runtime requirement flags must be booleans')
        mounts = tuple(self.mounts)
        if any(not isinstance(item, RuntimeMount) for item in mounts):
            raise ValueError('mounts require RuntimeMount values')
        targets = [PurePosixPath(item.target) for item in mounts]
        if any(a.is_relative_to(b) or b.is_relative_to(a)
               for i, a in enumerate(targets) for b in targets[i + 1:]):
            raise ValueError('runtime mount targets overlap')
        transports = tuple(self.transports)
        if not transports or any(value not in {'unix', 'tcp'} for value in transports) or len(set(transports)) != len(transports):
            raise ValueError('transports must select unique unix/tcp values')
        object.__setattr__(self, 'environment', _environment(self.environment))
        object.__setattr__(self, 'mounts', mounts)
        object.__setattr__(self, 'transports', transports)


@dataclass(frozen=True, slots=True)
class EngineCapabilities:
    name: str
    artifact_kinds: tuple[str, ...]
    gpu: bool
    network_isolation: bool
    read_only_root: bool
    transports: tuple[str, ...] = ('unix', 'tcp')
    temporary_exec: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', self.name):
            raise ValueError('engine name must be a literal identifier')
        if any(type(getattr(self, name)) is not bool for name in ('gpu', 'network_isolation', 'read_only_root', 'temporary_exec')):
            raise ValueError('engine capability flags must be booleans')
        for name, supported in (('artifact_kinds', {'oci', 'sif', 'local'}), ('transports', {'unix', 'tcp'})):
            values = tuple(getattr(self, name))
            if any(value not in supported for value in values) or len(set(values)) != len(values):
                raise ValueError(f'engine {name} must contain unique supported values')
            object.__setattr__(self, name, values)


def negotiate(requirements: RuntimeRequirements, capabilities: EngineCapabilities, *, artifact=None, endpoint=None):
    issues = []
    for flag in ('gpu', 'network_isolation', 'read_only_root', 'temporary_exec'):
        if getattr(requirements, flag) and not getattr(capabilities, flag):
            issues.append(flag)
    if artifact is not None and artifact.kind not in capabilities.artifact_kinds:
        issues.append(f'artifact kind {artifact.kind}')
    if endpoint is not None and (endpoint.transport not in requirements.transports
                                 or endpoint.transport not in capabilities.transports):
        issues.append(f'endpoint transport {endpoint.transport}')
    if issues:
        raise ExecutionCompatibilityError(f'engine {capabilities.name} cannot satisfy: {", ".join(issues)}')


@dataclass(frozen=True, slots=True)
class LaunchRequest:
    name: str
    artifact: Artifact
    command: tuple[str, ...]
    requirements: RuntimeRequirements = field(default_factory=RuntimeRequirements)
    environment: Mapping[str, str] = field(default_factory=dict)
    endpoint: Endpoint | None = None
    network: str = 'none'
    groups: tuple[int, ...] = ()
    scratch_memory_mb: int = 512
    gpu_device: str | None = None
    interactive: bool = False
    owner_token: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', self.name):
            raise ValueError('service name must be a literal identifier')
        if not isinstance(self.artifact, Artifact) or not isinstance(self.requirements, RuntimeRequirements):
            raise ValueError('launch requires Artifact and RuntimeRequirements values')
        if isinstance(self.command, str):
            raise ValueError('launch command must contain arguments, not a shell string')
        command = tuple(self.command)
        if not command:
            raise ValueError('launch command is empty')
        for value in command:
            _text(value, 'command argument')
        if self.network not in {'none', 'host'}:
            raise ValueError('network must be none or host')
        if self.requirements.network_isolation and self.network != 'none':
            raise ExecutionCompatibilityError('network-isolated service cannot use host networking')
        groups = tuple(self.groups)
        if any(type(group) is not int or group < 0 for group in groups) or len(set(groups)) != len(groups):
            raise ValueError('supplementary groups must be unique non-negative integers')
        if type(self.scratch_memory_mb) is not int or not 1 <= self.scratch_memory_mb <= 1048576:
            raise ValueError('scratch memory must be a positive bounded MiB count')
        if type(self.interactive) is not bool or not re.fullmatch(r'[0-9a-f]{32}', self.owner_token):
            raise ValueError('interactive must be boolean and owner token must be a UUID hex value')
        if self.gpu_device is not None:
            if not self.requirements.gpu:
                raise ValueError('GPU device requires a GPU request')
            gpu_device_list(self.gpu_device)
        object.__setattr__(self, 'groups', groups)
        overlap = set(self.environment) & set(self.requirements.environment)
        if overlap:
            raise ValueError('engine and plugin environment overlap: ' + ', '.join(sorted(overlap)))
        object.__setattr__(self, 'environment', _environment(self.environment))
        object.__setattr__(self, 'command', command)

"""Engine negotiation, endpoint wiring and ownership, without model knowledge."""
from contextlib import contextmanager
import json
import os
import signal
import subprocess
import sys
import time

from ovlab_execution_sdk import EngineCapabilities, Endpoint, ExecutionCompatibilityError, negotiate
from .execution_engines import ApptainerEngine, DockerEngine

_EXTERNAL = EngineCapabilities('external', (), True, False, False, ('tcp',))


def negotiate_policy(binding, requirements):
    engine = binding.get('engine', 'docker')
    endpoint = Endpoint(**binding['endpoint']) if 'endpoint' in binding else Endpoint('unix', path='/run/ovlab/policy.sock')
    capabilities = {'docker': DockerEngine.capabilities, 'apptainer': ApptainerEngine().capabilities_for(requirements),
                    'external': _EXTERNAL}[engine]
    negotiate(requirements, capabilities, endpoint=endpoint)
    if endpoint.transport == 'tcp' and requirements.network_isolation:
        raise ExecutionCompatibilityError('TCP policy placement cannot satisfy required network isolation')
    return endpoint


def wire_policy_services(document, policy_service, benchmark_service, binding, policy_needs, benchmark_needs):
    """Project a negotiated link into the Compose adapter; no processes start."""
    endpoint = negotiate_policy(binding, policy_needs)
    negotiate(benchmark_needs, DockerEngine.capabilities, endpoint=endpoint)
    if endpoint.transport == 'unix':
        return document
    if benchmark_needs.network_isolation:
        raise ExecutionCompatibilityError('TCP benchmark placement cannot satisfy required network isolation')
    benchmark = document['services'][benchmark_service]
    policy = document['services'][policy_service]
    topology = f'{benchmark_service}--tcp--{binding.get("engine", "docker")}-policy'
    for service in (benchmark, policy):
        service['network_mode'] = 'host'
        service['environment']['OVLAB_SERVICE_TOPOLOGY'] = topology
        service['environment']['OVLAB_OFFLINE_MODE'] = 'artifact-downloads-disabled,host-network'
        service['environment']['OVLAB_EXECUTION_BACKEND'] = json.dumps(binding, sort_keys=True, separators=(',', ':')).replace('$', '$$')
        service['environment']['OVLAB_MOUNT_CONTRACT'] = service['environment']['OVLAB_MOUNT_CONTRACT'].replace(',rpc-rw', '')
    benchmark['environment']['OVLAB_POLICY_ENDPOINT'] = json.dumps(endpoint.document(), separators=(',', ':'))
    benchmark['environment'].pop('OVLAB_POLICY_SOCKET', None)
    if binding.get('engine', 'docker') == 'docker':
        policy['command'] = ['deploy', 'serve', '${OVLAB_EXPERIMENT_CONFIG:?experiment required}',
                             '--host', endpoint.host, '--port', str(endpoint.port), '--persistent']
        policy['healthcheck']['test'] = ['CMD', 'ovlab', '_worker', 'health', '--host', endpoint.host,
                                        '--port', str(endpoint.port), '--json']
    else:
        document['services'].pop(policy_service)
        benchmark.pop('depends_on', None)
    for service in document['services'].values():
        service['volumes'] = [row for row in service['volumes'] if row != 'rpc-policy:/run/ovlab']
    document.pop('volumes', None)
    return document


def remote_policy_adapter(root, reference, environment, *, config_root=None):
    from ovlab_remote_policy import RemotePolicyAdapter, TcpPolicyClient
    from ovlab_remote_policy.errors import RemotePolicyProtocolError
    from ovlab_remote_policy.protocol import PROTOCOL_VERSION
    from .policy_execution_identity import policy_execution_identity
    try:
        endpoint = Endpoint(**json.loads(environment['OVLAB_POLICY_ENDPOINT']))
    except (TypeError, ValueError) as exc:
        raise ExecutionCompatibilityError(f'invalid policy endpoint: {exc}') from exc
    if endpoint.transport != 'tcp' or endpoint.protocol != PROTOCOL_VERSION:
        raise ExecutionCompatibilityError('cross-engine policy endpoint requires TCP with OVLAB RPC v2')
    expected = policy_execution_identity(root, reference, environment, config_root=config_root)

    def validate(handshake):
        runtime = handshake.get('runtime_versions', {})
        if runtime.get('execution_policy_sha256') != expected:
            raise RemotePolicyProtocolError('endpoint policy/config/checkpoint identity differs from the selected policy; configure and rebuild the service')
        if runtime.get('execution_service_persistent') != 'true':
            raise RemotePolicyProtocolError('cross-engine policy service must use --persistent')

    try:
        placement = json.loads(environment.get('OVLAB_EXECUTION_BACKEND', '{"engine":"external"}'))
        engine = placement['engine']
        if engine not in {'docker', 'external', 'apptainer'}:
            raise ValueError('unknown placement')
    except (KeyError, TypeError, ValueError) as exc:
        raise ExecutionCompatibilityError('invalid execution backend provenance') from exc
    class ExecutionPolicyAdapter(RemotePolicyAdapter):
        def rollout_identity(self):
            from .rollout_coordinator import stable_backend
            identity = super().rollout_identity()
            versions = dict(identity["runtime_versions"])
            if backend := versions.get("deployment_execution_backend"):
                versions["deployment_execution_backend"] = stable_backend(backend)
            return {**identity, "runtime_versions": versions}

    return ExecutionPolicyAdapter(TcpPolicyClient(endpoint.host, endpoint.port), identity_validator=validate,
        close_remote_session=False, transport_metadata={**endpoint.document(), 'engine': engine,
            'ownership': 'external' if engine == 'external' else 'ovlab'})


def check_endpoint(endpoint):
    """Health probes must not initialize a session or terminate someone else's service."""
    from ovlab_remote_policy import TcpPolicyClient
    client = TcpPolicyClient(endpoint.host, endpoint.port, request_timeout_s=2.0)
    try:
        client.connect()
        health = client.health()
        if health['state'] != 'ready':
            raise ExecutionCompatibilityError(f"policy endpoint is not ready (state={health['state']!r})")
    finally:
        client.close_socket()


def preflight_policy(binding, *, expected_labels=None):
    if binding.get('engine', 'docker') == 'apptainer':
        from ovlab_execution_sdk import Artifact
        if 'artifact' not in binding:
            raise ExecutionCompatibilityError('select a pinned SIF or use a prepared artifact catalog with the engines backend')
        engine = ApptainerEngine(binding.get('executable', 'apptainer'))
        if not engine.available():
            raise ExecutionCompatibilityError('execution engine apptainer is unavailable; install it or select another engine')
        artifact = Artifact('sif', binding['artifact'], binding['sha256'])
        engine.verify_artifact(artifact)
        if expected_labels:
            labels = engine.inspect_labels(artifact)
            if any(labels.get(key) != value for key, value in expected_labels.items()):
                raise ExecutionCompatibilityError('SIF build metadata differs from the selected plugin sources/recipe/contract; rebuild and convert the policy image')


@contextmanager
def policy_process(binding, request=None, *, timeout_s=900, popen=subprocess.Popen):
    """Only a process created here belongs to OVLAB and may be terminated here."""
    kind = binding.get('engine', 'docker')
    if kind == 'docker':
        yield
        return
    endpoint = Endpoint(**binding['endpoint'])
    if kind == 'external':
        check_endpoint(endpoint)
        yield
        return
    if request is None:
        raise ExecutionCompatibilityError('managed Apptainer policy requires a launch request')
    engine = ApptainerEngine(binding.get('executable', 'apptainer'))
    command = engine.compile(request)
    preflight_policy(binding)
    if hasattr(engine, 'verify_runtime'):
        engine.verify_runtime(request)
    # Never adopt an existing listener, even if it happens to be compatible.
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((endpoint.host, endpoint.port))
        except OSError as exc:
            raise ExecutionCompatibilityError('managed policy endpoint is already in use or is not local') from exc
    values = {key: value for key, value in os.environ.items()
              if not key.startswith(('APPTAINER_', 'APPTAINERENV_', 'SINGULARITY_', 'SINGULARITYENV_'))}
    values.update(command.environment)
    if hasattr(engine, 'executable'):
        from pathlib import Path
        prefix = 'SINGULARITYENV_' if Path(engine.executable).name == 'singularity' else 'APPTAINERENV_'
        values[prefix + 'OVLAB_EXECUTION_BACKEND'] = json.dumps({**binding, 'artifact_runtime': command.artifact_identity}, sort_keys=True)
    process = popen(command.arguments, env=values, start_new_session=True, stdout=sys.stderr, stderr=sys.stderr)
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            if process.poll() is not None:
                raise ExecutionCompatibilityError(f'Apptainer policy exited before readiness: {process.returncode}')
            try:
                check_endpoint(endpoint)
                break
            except (OSError, RuntimeError) as exc:
                if time.monotonic() >= deadline:
                    raise ExecutionCompatibilityError('timed out waiting for Apptainer policy readiness') from exc
                time.sleep(0.1)
        yield
        if process.poll() is not None:
            raise ExecutionCompatibilityError(f'Apptainer policy exited unexpectedly: {process.returncode}')
    finally:
        if process.poll() is None:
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
        engine.verify_artifact(request.artifact)

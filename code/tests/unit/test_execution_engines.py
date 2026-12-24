"""Engine negotiation rejects unsatisfied needs before starting a process."""
from dataclasses import replace
import hashlib

import pytest
from ovlab_execution_sdk import Artifact, Endpoint, LaunchRequest, RuntimeMount, RuntimeRequirements, ExecutionCompatibilityError
from ovlab_benchctl.execution_engines import ApptainerEngine, DockerEngine, ExecutionEngines


def request(**kwargs):
    return LaunchRequest('policy', Artifact('oci', 'sha256:' + 'a' * 64), ('ovlab', 'deploy', 'serve', '/config.yaml'), **kwargs)


def test_docker_preserves_literal_arguments_and_immutable_image():
    spec = request(requirements=RuntimeRequirements(mounts=(RuntimeMount('/host/a path', '/data'),)),
                   environment={'TEXT': 'literal,$(never-execute)'})
    command = DockerEngine().compile(spec)
    assert command.arguments[-4:] == ('sha256:' + 'a' * 64, 'deploy', 'serve', '/config.yaml')
    assert 'TEXT=literal,$(never-execute)' in command.arguments
    assert 'type=bind,source=/host/a path,target=/data,readonly' in command.arguments
    assert '--pull=never' in command.arguments


@pytest.mark.parametrize("required,flag", [(True, "exec"), (False, "noexec")])
def test_docker_executes_only_explicitly_requested_private_scratch(required, flag):
    command = DockerEngine().compile(request(requirements=RuntimeRequirements(temporary_exec=required)))
    mount = command.arguments[command.arguments.index("--tmpfs") + 1]
    assert mount.startswith(f"/tmp:rw,{flag},nosuid,nodev,")
    assert mount.endswith("uid=10001,gid=10001,mode=0700")


def test_engine_rejects_artifact_and_network_mismatch():
    with pytest.raises(ExecutionCompatibilityError, match='artifact kind'):
        ApptainerEngine().compile(request())
    with pytest.raises(ExecutionCompatibilityError, match='network'):
        replace(request(), artifact=Artifact('sif', '/model.sif', 'a' * 64), network='host',
                requirements=RuntimeRequirements(network_isolation=True))


def test_apptainer_compiles_sif_gpu_readonly_mounts_and_literal_environment():
    spec = replace(request(environment={'JSON': '{"items":[1,2]}'}),
                   artifact=Artifact('sif', '/model.sif', 'a' * 64), network='host',
                   requirements=RuntimeRequirements(gpu=True, mounts=(RuntimeMount('/host', '/data'),)))
    command = ApptainerEngine().compile(spec)
    assert '--nv' in command.arguments and '/host:/data:ro' in command.arguments
    assert '--no-eval' in command.arguments
    assert 'hostfs,cwd,bind-paths' in command.arguments
    assert command.environment['APPTAINERENV_JSON'] == '{"items":[1,2]}'
    assert command.artifact_identity['kind'] == 'sif'


def test_changed_sif_is_rejected_before_runner(tmp_path, monkeypatch):
    path = tmp_path / 'model.sif';path.write_bytes(b'changed')
    engine = ApptainerEngine();monkeypatch.setattr(engine, 'available', lambda: True)
    engines = ExecutionEngines();engines._engines['apptainer'] = engine
    spec = replace(request(), artifact=Artifact('sif', str(path), hashlib.sha256(b'original').hexdigest()), network='host')
    def forbidden(*args, **kwargs):
        pytest.fail('started a changed artifact')
    with pytest.raises(ExecutionCompatibilityError, match='sha256'):
        engines.run('apptainer', spec, runner=forbidden)


@pytest.mark.parametrize('port', [0, 65536, True])
def test_endpoint_rejects_invalid_port(port):
    with pytest.raises(ValueError): Endpoint('tcp', host='localhost', port=port)


def test_requirements_are_immutable_and_mount_conflicts_are_rejected():
    environment = {'VAR': 'original'}
    spec = RuntimeRequirements(environment=environment)
    environment['VAR'] = 'edited'
    assert spec.environment['VAR'] == 'original'
    with pytest.raises(ValueError, match='overlap'):
        RuntimeRequirements(mounts=(RuntimeMount('/a', '/data'), RuntimeMount('/b', '/data/nested')))


def test_placement_is_explicit_and_never_falls_back_to_docker():
    from ovlab_benchctl.execution_bindings import execution_bindings
    from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigSchemaError
    assert execution_bindings({}) == {}
    with pytest.raises(ConfigSchemaError): execution_bindings({'policy': {'engine': 'typo'}})
    assert execution_bindings({'benchmark': {'engine': 'apptainer'}})['benchmark']['engine'] == 'apptainer'
    with pytest.raises(ConfigCompatibilityError): execution_bindings({'benchmark': {'engine': 'external'}})
    value = execution_bindings({'policy': {'engine': 'external', 'endpoint': {'transport': 'tcp', 'host': '127.0.0.1', 'port': 8123}}})
    assert value['policy']['endpoint']['port'] == 8123


def test_mutable_docker_tag_is_not_accepted_as_resolved_launch_artifact():
    with pytest.raises(ExecutionCompatibilityError, match='immutable'):
        DockerEngine().compile(replace(request(), artifact=Artifact('oci', 'model:latest')))


def test_sif_metadata_is_parsed_without_running_the_container():
    from types import SimpleNamespace
    import json
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps({'data': {'attributes': {'labels': {'plugin': 'pinned'}}}}))
    artifact = Artifact('sif', '/model.sif', 'a' * 64)
    assert ApptainerEngine().inspect_labels(artifact, runner=runner) == {'plugin': 'pinned'}
    assert calls == [['apptainer', 'inspect', '--json', '/model.sif']]


def test_wsl_gpu_uses_nvidia_toolkit_without_claiming_readonly_root(monkeypatch):
    import ovlab_benchctl.execution_engines as engines
    monkeypatch.setattr(engines, 'wsl_gpu_runtime', lambda: True)
    spec=replace(request(),artifact=Artifact('sif','/model.sif','a'*64),network='host',
                 requirements=RuntimeRequirements(gpu=True))
    command=ApptainerEngine().compile(spec)
    assert '--nvccli' in command.arguments and command.environment['NVIDIA_VISIBLE_DEVICES']=='all'
    assert command.artifact_identity['root_mode']=='private-writable-overlay'
    with pytest.raises(ExecutionCompatibilityError,match='read_only_root'):
        ApptainerEngine().compile(replace(spec,requirements=RuntimeRequirements(gpu=True,read_only_root=True)))


def test_apptainer_compiles_required_network_namespace_and_rejects_host_failure(monkeypatch):
    from types import SimpleNamespace
    spec=replace(request(),artifact=Artifact('sif','/model.sif','a'*64),network='none',
                 requirements=RuntimeRequirements(network_isolation=True))
    engine=ApptainerEngine()
    args=engine.compile(spec).arguments
    assert '--net' in args and args[args.index('--network')+1]=='none'
    monkeypatch.setattr('ovlab_benchctl.execution_engines.subprocess.run',
                        lambda *args,**kwargs: SimpleNamespace(returncode=1))
    with pytest.raises(ExecutionCompatibilityError,match='host does not permit'):
        engine.verify_runtime(spec)


def test_slurm_allocation_maps_logical_index_and_rejects_escape():
    from ovlab_benchctl.site_execution import bind_slurm_gpu
    spec = replace(request(), requirements=RuntimeRequirements(gpu=True), gpu_device='1')
    mapped, allocation = bind_slurm_gpu(spec, 'apptainer', {'SLURM_JOB_ID': '123', 'CUDA_VISIBLE_DEVICES': '2,5'})
    assert mapped.gpu_device == '5'
    assert allocation == {'visible_devices': ['2', '5'], 'requested': '1', 'selected': '5'}
    with pytest.raises(ExecutionCompatibilityError, match='outside'):
        bind_slurm_gpu(replace(spec, gpu_device='2'), 'apptainer', {'SLURM_JOB_ID': '123', 'CUDA_VISIBLE_DEVICES': '2,5'})
    with pytest.raises(ExecutionCompatibilityError, match='requires'):
        bind_slurm_gpu(spec, 'apptainer', {'SLURM_JOB_ID': '123'})
    with pytest.raises(ExecutionCompatibilityError, match='Apptainer'):
        bind_slurm_gpu(spec, 'docker', {'SLURM_JOB_ID': '123', 'CUDA_VISIBLE_DEVICES': '2,5'})


def test_slurm_binds_an_explicit_ordered_set_of_gpus(monkeypatch):
    from ovlab_benchctl.execution_jobs import bind_job

    monkeypatch.setattr('ovlab_benchctl.execution_engines.wsl_gpu_runtime', lambda: False)
    binding = {'engine': 'apptainer', 'executable': 'singularity', 'artifact': '/test.sif', 'sha256': 'a' * 64}
    spec = request(requirements=RuntimeRequirements(gpu=True), gpu_device='1,0', network='host')
    env = {'SLURM_JOB_ID': '123', 'CUDA_VISIBLE_DEVICES': 'GPU-abcd,5'}
    engine, bound, manager = bind_job(spec, environment=env, binding=binding)
    command = manager.engines.get(engine).compile(bound)
    assert bound.gpu_device == '5,GPU-abcd'
    assert command.environment['SINGULARITYENV_CUDA_VISIBLE_DEVICES'] == '5,GPU-abcd'
    with pytest.raises(ExecutionCompatibilityError, match='same Slurm device'):
        bind_job(replace(spec, gpu_device='0,GPU-abcd'), environment=env, binding=binding)
    with pytest.raises(ExecutionCompatibilityError, match='outside'):
        bind_job(replace(spec, gpu_device='0,2'), environment=env, binding=binding)
    with pytest.raises(ValueError, match='unique'):
        replace(spec, gpu_device='0,00')
    docker = DockerEngine().compile(spec)
    assert docker.arguments[docker.arguments.index('--shm-size') + 1] == "512m"
    assert docker.arguments[docker.arguments.index('--gpus') + 1] == '"device=1,0"'


def test_site_gpu_vendor_file_is_pinned_bound_and_recorded(tmp_path, monkeypatch):
    import json
    from ovlab_benchctl.execution_jobs import bind_job
    monkeypatch.setattr('ovlab_benchctl.execution_engines.wsl_gpu_runtime', lambda: False)
    vendor = tmp_path / '10_nvidia.json'; vendor.write_text('{"file_format_version":"1.0.0"}')
    digest = hashlib.sha256(vendor.read_bytes()).hexdigest()
    profile = tmp_path / 'local.yaml'
    profile.write_text(f'''execution:
  ovlab:
    apptainer:
      mounts:
        - source: {vendor}
          target: /site/nvidia.json
          sha256: {digest}
      environment:
        __EGL_VENDOR_LIBRARY_FILENAMES: /site/nvidia.json
''')
    spec = replace(request(), requirements=RuntimeRequirements(gpu=True), gpu_device='0', network='host')
    binding = {'engine': 'apptainer', 'artifact': '/test.sif', 'sha256': 'a' * 64}
    engine, bound, manager = bind_job(spec, environment={'OVLAB_LOCAL_PROFILE': str(profile),
        'SLURM_JOB_ID': '123', 'CUDA_VISIBLE_DEVICES': '3'}, binding=binding)
    command = manager.engines.get(engine).compile(bound)
    assert f'{vendor}:/site/nvidia.json:ro' in command.arguments
    assert command.environment['APPTAINERENV___EGL_VENDOR_LIBRARY_FILENAMES'] == '/site/nvidia.json'
    assert command.environment['APPTAINERENV_CUDA_VISIBLE_DEVICES'] == '3'
    provenance = json.loads(bound.environment['OVLAB_EXECUTION_BACKEND'])
    assert provenance['site']['mounts'][0]['sha256'] == digest
    assert provenance['scheduler_gpu']['selected'] == '3'
    vendor.write_text('changed')
    with pytest.raises(ExecutionCompatibilityError, match='SHA256'):
        bind_job(spec, environment={'OVLAB_LOCAL_PROFILE': str(profile)}, binding=binding)


@pytest.mark.parametrize("variable", ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"])
def test_explicit_gpu_assignment_rejects_environment_override(variable):
    spec = request(requirements=RuntimeRequirements(gpu=True, environment={variable: "all"}), gpu_device="2")
    with pytest.raises(ExecutionCompatibilityError, match=variable):
        DockerEngine().compile(spec)
    with pytest.raises(ExecutionCompatibilityError, match=variable):
        ApptainerEngine().compile(replace(spec, artifact=Artifact("sif", "/test.sif", "a" * 64)))

"""Real process lifecycle, output draining, and Docker ownership boundaries."""
from dataclasses import replace
import json
from types import SimpleNamespace
import subprocess
import sys

import pytest
from ovlab_execution_sdk import Artifact, LaunchRequest, RuntimeRequirements, ExecutionCompatibilityError
from ovlab_benchctl.execution_engines import DockerEngine, EngineCommand, ExecutionEngines
from ovlab_benchctl.managed_jobs import ManagedJobs


def request(command):
    return LaunchRequest('fixture', Artifact('local', sys.executable), tuple(command))


def jobs():
    class LocalFixture:
        def compile(self, request): return EngineCommand(request.command, {}, {})
        def available(self): return True
    registry = ExecutionEngines();registry.register('fixture', LocalFixture())
    return ManagedJobs(engines=registry)


def test_drains_large_batch_output_and_records_completed_job():
    result=jobs().run('fixture', request((sys.executable,'-c','print("x" * 200000)')),
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
    assert result['exit_code']==0 and len(result['stdout'])==200001
    assert result['finished_ns']>=result['started_ns'] and result['ownership']=='ovlab'


def test_failure_reaps_only_owned_process():
    with pytest.raises(RuntimeError, match='benchmark failed'):
        with jobs().start('fixture',request((sys.executable,'-c','import time; time.sleep(120)'))) as job:
            process=job.process
            raise RuntimeError('benchmark failed')
    assert process.poll() is not None


def test_timeout_reaps_process():
    manager=jobs()
    captured=[]
    original=manager.popen
    def start(*args,**kwargs):
        process=original(*args,**kwargs);captured.append(process);return process
    manager.popen=start
    with pytest.raises(subprocess.TimeoutExpired):
        manager.run('fixture',request((sys.executable,'-c','import time; time.sleep(120)')),timeout=.05)
    assert captured[0].poll() is not None


def test_docker_cleanup_refuses_another_execution():
    spec=replace(request(('python',)), artifact=Artifact('oci','sha256:'+'a'*64))
    commands=[]
    def runner(command,**kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0,stdout=json.dumps({'io.github.ovlab.execution-owner':'other'}))
    with pytest.raises(ExecutionCompatibilityError,match='another execution'):
        DockerEngine().cleanup(spec, environment={}, runner=runner)
    assert len(commands)==1


def test_unavailable_daemon_is_not_successful_cleanup():
    with pytest.raises(ExecutionCompatibilityError,match='cannot confirm'):
        DockerEngine().cleanup(request(('python',)),environment={},
            runner=lambda *args,**kwargs: SimpleNamespace(returncode=1,stdout=''))


def test_daemon_loss_during_removal_does_not_claim_successful_cleanup():
    spec=request(('python',))
    def runner(command,**kwargs):
        if command[:2]==['docker','inspect'] and '--format' in command:
            return SimpleNamespace(returncode=0,stdout=json.dumps({'io.github.ovlab.execution-owner':spec.owner_token}))
        return SimpleNamespace(returncode=1,stdout='')
    with pytest.raises(ExecutionCompatibilityError,match='cannot confirm'):
        DockerEngine().cleanup(spec,environment={},runner=runner)


def test_training_resources_compile_without_training_specific_engine_code():
    spec=LaunchRequest('train',Artifact('oci','sha256:'+'a'*64),('python','-m','worker'),
        RuntimeRequirements(gpu=True),groups=(1000,),scratch_memory_mb=4096,gpu_device='0',interactive=True)
    args=DockerEngine().compile(spec).arguments
    assert '--tty' in args and 'device=0' in args and '--group-add' in args
    assert any('size=4096m' in value for value in args)
    assert f'io.github.ovlab.execution-owner={spec.owner_token}' in args

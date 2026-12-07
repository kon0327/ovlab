"""Bind neutral jobs to explicit engines and immutable execution artifacts."""
from dataclasses import replace
import json
from types import SimpleNamespace
import subprocess

from ovlab_execution_sdk import Artifact, ExecutionCompatibilityError
from .execution_artifacts import from_environment
from .execution_engines import ExecutionEngines
from .managed_jobs import ManagedJobs


def bind_job(request, *, environment, binding=None):
    artifacts=from_environment(environment)
    selected=dict(binding or {})
    engine=selected.get('engine', 'apptainer' if artifacts is not None else 'docker')
    if engine not in {'docker','apptainer'}:
        raise ExecutionCompatibilityError('batch/service jobs require a managed Docker or Apptainer engine')
    origin=request.artifact.reference if request.artifact.kind=='oci' else None
    if engine=='apptainer':
        if 'artifact' in selected:
            artifact=Artifact('sif',selected['artifact'],selected['sha256'])
        elif request.artifact.kind=='sif': artifact=request.artifact
        elif artifacts is not None:
            artifacts.inspect(origin)
            artifact=artifacts.artifact(origin)
        else:
            raise ExecutionCompatibilityError('Apptainer execution requires a pinned SIF or prepared execution catalog')
        executable=selected.get('executable') or (artifacts.engine.executable if artifacts else 'apptainer')
        # Host networking is an explicit catalog/binding choice, never a promised isolation guarantee.
        network=selected.get('network') or ('none' if request.requirements.network_isolation
            else artifacts.document['network'] if artifacts else request.network)
    else:
        artifact=request.artifact;executable='apptainer';network=request.network
    from .site_execution import bind_site, bind_slurm_gpu
    request, site = bind_site(request, engine, environment)
    request, allocation = bind_slurm_gpu(request, engine, environment)
    controls=dict(request.environment)
    if 'OVLAB_EXECUTION_BACKEND' in request.requirements.environment:
        raise ExecutionCompatibilityError('plugin environment cannot replace execution provenance')
    controls['OVLAB_EXECUTION_BACKEND']=json.dumps({'engine':engine,'ownership':'ovlab',
        'origin_image_id':origin,'artifact':{'kind':artifact.kind,'reference':artifact.reference,'sha256':artifact.sha256},
        'network':network, 'artifact_catalog_sha256':artifacts.sha256 if artifacts else None,
        'site':site, 'scheduler_gpu':allocation},sort_keys=True,separators=(',',':'))
    bound=replace(request,artifact=artifact,environment=controls,network=network)
    engines=ExecutionEngines(apptainer_executable=executable)
    # Compile before any process or model is started.
    engines.get(engine).compile(bound)
    return engine,bound,ManagedJobs(engines=engines,environment=environment)


def run_job(request, *, environment, binding=None, capture_output=False, stdout=None, stderr=None, timeout=None):
    engine,bound,manager=bind_job(request,environment=environment,binding=binding)
    receipt=manager.run(engine,bound,stdout=subprocess.PIPE if capture_output else stdout,
                        stderr=subprocess.PIPE if capture_output else stderr,timeout=timeout)
    return SimpleNamespace(returncode=receipt['exit_code'],stdout=receipt.get('stdout'),
                           stderr=receipt.get('stderr'),receipt=receipt)

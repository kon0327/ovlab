"""Independent policy/benchmark jobs with immutable modules and no Compose calls."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

from ovlab_core.experiment_scope import ExperimentScope
from ovlab_execution_sdk import Artifact, Endpoint, LaunchRequest, RuntimeMount, RuntimeRequirements, ExecutionCompatibilityError
from .benchmark_plugins import require_worker_placement
from .config_bundle import ConfigBundleBuilder
from .evaluation_plan import EvaluationDeploymentError, EvaluationPlan
from .evaluation_preparation import EvaluationPreparation
from .source_checks import preview_sources
from .execution_artifacts import from_environment
from .execution_bindings import policy_requirements
from .execution_jobs import bind_job, run_job
from .registry import with_registry
from .strict_yaml import dumps
from .rollout_coordinator import RolloutLaunch, storage_mode
from .rollout_protocol import RolloutWorkersRequired


def _try_assembly(rollout, request, policies, environment, binding):
    """Only the benchmark container can resolve the full plan and verify the store."""
    if rollout is None or not (rollout.store / 'state.json').is_file():
        return None
    controls = dict(request.environment, OVLAB_ROLLOUT_ASSEMBLY_ONLY='1')
    if policies:
        controls['OVLAB_ROLLOUT_POLICY_BACKEND'] = policies[0][1].environment['OVLAB_EXECUTION_BACKEND']
    result = run_job(replace(request, environment=controls), environment=environment, binding=binding,
                     stdout=sys.stderr, stderr=sys.stderr)
    if result.returncode == RolloutWorkersRequired.exit_code:
        return None
    if result.returncode:
        raise EvaluationDeploymentError(f'offline rollout assembly failed with exit code {result.returncode}')
    return result


def _with_policy_service(bundle, document):
    """Preserve peer capabilities while removing host-only placement choices.

    Policy resolution needs benchmark observations and method claims, even though
    serving a policy never instantiates the benchmark or its execution engine.
    """
    reference='.ovlab-policy-service.yaml'
    if any(row['path']==reference for row in bundle.files):
        raise ExecutionCompatibilityError('reserved policy service configuration is already in the bundle')
    service=deepcopy(document)
    service.pop('extends',None)
    for key in ('backend','execution','offline'):
        service.get('deployment',{}).pop(key,None)
    text=dumps(service)
    files=tuple(sorted((*bundle.files,{'path':reference,'size':len(text.encode()),
                                    'sha256':hashlib.sha256(text.encode()).hexdigest()}),key=lambda row:row['path']))
    identity={key:value for key,value in bundle.document().items() if key!='bundle_sha256'}
    identity['files']=files
    sha=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return replace(bundle,files=files,sha256=sha,overlays=(*bundle.overlays,(reference,text)))


class EngineEvaluation(EvaluationPreparation):
    """Reuse configuration/artifact preparation; own execution through neutral jobs."""
    def _managed_policy(self, plan):
        binding=self._execution_binding(plan)
        return binding['engine']!='external' and (binding['engine']=='docker' or 'artifact' not in binding)

    def _binding(self, plan, role):
        binding=deepcopy(plan.execution.get(role,{}))
        binding.setdefault('engine','apptainer' if from_environment(self.environment) else 'docker')
        return binding

    @with_registry
    @preview_sources
    def run(self, plan: EvaluationPlan, *, dry_run=False):
        if plan.backend != "engines":
            raise EvaluationDeploymentError("Independent engines require an engines evaluation plan")
        builder=ConfigBundleBuilder(self.repository_root)
        document=builder.load_component(plan.experiment,'experiment')
        if document.get('deployment',{}).get('backend')=='compose':
            raise ExecutionCompatibilityError('Compose backend cannot launch an independent benchmark engine')
        policy_binding=self._binding(plan,'policy');benchmark_binding=self._binding(plan,'benchmark')
        endpoint_spec=policy_binding.get('endpoint')
        if not endpoint_spec:
            raise ExecutionCompatibilityError('independent engines require an explicit TCP policy endpoint')
        endpoint=Endpoint(**endpoint_spec)
        if endpoint.transport!='tcp': raise ExecutionCompatibilityError('independent engines require TCP')
        bundle=builder.build(plan.experiment,plan.execution_profile,
            quantization=plan.quantization if plan.quantization_source=='cli' else None)
        bundle=_with_policy_service(bundle,document)
        static_mounts=self._runtime_mounts(plan,check_files=not dry_run)
        policy_needs=policy_requirements(self._plugin(plan),self._policy_document(plan),self.repository_root,self.environment,static_mounts)
        _,benchmark_needs=self._benchmark_runtime(plan)
        if (policy_needs.network_isolation or benchmark_needs.network_isolation
                or any(binding.get('network') == 'none' for binding in (policy_binding, benchmark_binding))):
            raise ExecutionCompatibilityError('TCP execution cannot satisfy required network isolation')
        if 'tcp' not in policy_needs.transports or 'tcp' not in benchmark_needs.transports:
            raise ExecutionCompatibilityError('plugins must support the selected TCP policy transport')
        external = policy_binding['engine'] == 'external'
        rollout = RolloutLaunch.parse(self.environment,
            managed=None if external else endpoint, external=endpoint if external else None)
        endpoints = rollout.endpoints if rollout else (endpoint,)
        if dry_run:
            if rollout:
                require_worker_placement(self._benchmark(plan), worker_count=len(endpoints), gpu=benchmark_needs.gpu)
            return {**plan.document(side_effects_performed=False),'deployment':'engines','config_bundle':bundle.summary(),
                    'execution':{'policy':policy_binding,'benchmark':benchmark_binding},
                    **({'rollouts': {'workers': len(endpoints), 'block_size': rollout.block_size,
                                     'endpoints': [ep.document() for ep in endpoints]}} if rollout else {}),
                    'requires':['immutable role artifacts','verified checkpoint','compatible metric/report locks']}
        self._preflight_bind_sources(plan)
        images, metrics, report = self.prepare_modules(plan, bundle)
        benchmark_descriptor=self._benchmark(plan).descriptor['deployment']
        policy_descriptor=self._plugin(plan).descriptor['deployment']
        benchmark_image=metrics['evaluation']['image_id'] if metrics else images[benchmark_descriptor['role']]
        checkpoint=self._resolve_checkpoint(plan)
        runs=self._bind_source(plan,'OVLAB_RUNS_ROOT')
        exports=self._bind_source(plan,'OVLAB_EXPORTS_ROOT') or runs.parent/'exports'
        scope=ExperimentScope.from_environment(self.environment)
        receipts={}
        job_environment = dict(self.environment)
        if plan.local_profile:
            job_environment['OVLAB_LOCAL_PROFILE'] = plan.local_profile
        rollout_env = rollout.container_environment(runs, gpu=benchmark_needs.gpu) if rollout else {}
        if rollout:
            rollout_env['OVLAB_ROLLOUT_STORAGE'] = storage_mode(self.environment)
            self._ensure_scoped_directory(runs, rollout.store)
        with ExitStack() as gpu_locks, builder.materialize(bundle) as frozen:
            selected_gpu = gpu_locks.enter_context(self._gpu_lease(
                plan, policy_needs, benchmark_needs, count=len(endpoints)))
            devices = selected_gpu.split(',') if selected_gpu else ()
            if benchmark_needs.gpu and len(devices) > 1 and benchmark_binding['engine'] == 'docker':
                if any(not item.isdecimal() for item in devices) or sorted(devices, key=int) != devices:
                    raise ExecutionCompatibilityError('sharded Docker benchmark requires ascending numeric GPU selectors')
            common={'OVLAB_ROOT':'/opt/ovlab',
                'OVLAB_EXTENSION_REGISTRY':'/opt/ovlab/configs/extensions/registry.json',
                'OVLAB_LOCAL_PROFILE':'/opt/ovlab/configs/plugins/runtime-profile.yaml',
                'OVLAB_CONFIG_BUNDLE_SHA256':bundle.sha256,'OVLAB_DEPLOYMENT_PROFILE':plan.profile,
                'OVLAB_EXECUTION_PROFILE':f'/opt/ovlab/configs/{bundle.execution_profile}' if bundle.execution_profile else '',
                'OVLAB_RESOLVED_CHECKPOINT_ID':checkpoint.spec.resource_id,
                'OVLAB_RESOLVED_CHECKPOINT_CONTAINER_PATH':checkpoint.container_path,
                'OVLAB_CHECKPOINT_REPOSITORY':checkpoint.spec.repo_id,'OVLAB_CHECKPOINT_REVISION':checkpoint.spec.revision,
                'OVLAB_CHECKPOINT_SHA256':checkpoint.spec.expected_sha256,'OVLAB_CHECKPOINT_SOURCE_KIND':checkpoint.source_kind,
                'OVLAB_SERVICE_TOPOLOGY':'policy--tcp--benchmark',
                'OVLAB_OFFLINE_MODE':'artifact-downloads-disabled,host-network',
                'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HOME':'/tmp/huggingface',
                'HF_HUB_CACHE':'/tmp/huggingface/hub','HF_MODULES_CACHE':'/tmp/transformers-modules'}
            if self.environment.get("OVLAB_WORKFLOW_TARGET"):
                common["OVLAB_WORKFLOW_TARGET"] = self.environment["OVLAB_WORKFLOW_TARGET"]
            for row in static_mounts:
                if row.get('environment'): common[row['environment']]=row['target']
            controls=(RuntimeMount(str(frozen),'/opt/ovlab/configs'),)
            shared=tuple(RuntimeMount(row['source'],row['target'],required_files=tuple(row.get('required_files',()))) for row in static_mounts)
            benchmark_targets={mount.target for mount in benchmark_needs.mounts}
            for mount in shared:
                existing=next((m for m in benchmark_needs.mounts if m.target==mount.target),None)
                if existing and (existing.source!=mount.source or existing.read_only!=mount.read_only):
                    raise ExecutionCompatibilityError('policy and benchmark disagree about a shared static resource')
            benchmark_needs=replace(benchmark_needs,mounts=(*controls,*benchmark_needs.mounts,
                *(mount for mount in shared if mount.target not in benchmark_targets),RuntimeMount(str(runs),'/var/lib/ovlab/runs',False)))
            output=scope.runs_root(Path('/var/lib/ovlab/runs'),'evaluate') if scope else Path('/var/lib/ovlab/runs/evaluate')
            benchmark_env={**common,**rollout_env,'OVLAB_POLICY_ENDPOINT':json.dumps(endpoint.document()),'OVLAB_POSTPROCESSING_MODE':'external',
                           'OVLAB_ARTIFACT_UMASK':'0007','NVIDIA_DRIVER_CAPABILITIES':'compute,graphics,utility'}
            if scope: benchmark_env.update(OVLAB_EXPERIMENT_ID=scope.experiment_id,OVLAB_EXPERIMENT_NODE=scope.node_path)
            if metrics: benchmark_env.update(OVLAB_METRIC_EXECUTION=json.dumps(metrics),OVLAB_MODULE_ARTIFACT_ROOT='/opt/ovlab/module-artifact')
            benchmark_request=LaunchRequest('ovlab-benchmark',Artifact('oci',benchmark_image),
                ('ovlab','_native-run',f'/opt/ovlab/configs/{bundle.experiment}','--output-root',str(output)),
                benchmark_needs,benchmark_env,endpoint,'host',groups=(int(self.environment.get('OVLAB_HOST_ARTIFACT_GID',__import__('os').getgid())),),
                gpu_device=selected_gpu if benchmark_needs.gpu else None)
            validation=replace(benchmark_request,name='ovlab-compatibility',
                gpu_device=None,
                command=('ovlab','config','validate',f'/opt/ovlab/configs/{bundle.experiment}','--mode','runtime','--json'),
                requirements=replace(benchmark_needs,gpu=False,
                    mounts=(*benchmark_needs.mounts,RuntimeMount(str(checkpoint.host_path),checkpoint.container_path))))
            # Compile both roles before starting validation or loading a model.
            bind_job(benchmark_request,environment=job_environment,binding=benchmark_binding)
            policies = []
            if not external:
                if policy_binding['engine']=='apptainer' and 'artifact' in policy_binding:
                    policy_artifact=Artifact('sif',policy_binding['artifact'],policy_binding['sha256'])
                    from .execution_backend import preflight_policy
                    from .plugin_identity import PLUGIN_BUILD_LABEL,plugin_build_identity
                    preflight_policy(policy_binding,expected_labels={'io.github.ovlab.role':policy_descriptor['role'],
                        PLUGIN_BUILD_LABEL:plugin_build_identity(self.repository_root,policy_descriptor['role']),
                        self._IMAGE_CONTRACT_LABEL:self._POLICY_CONTRACT})
                else: policy_artifact=Artifact('oci',images[policy_descriptor['role']])
                policy_needs=replace(policy_needs,mounts=(*controls,RuntimeMount(str(checkpoint.host_path),checkpoint.container_path),*policy_needs.mounts))
                for rank, peer in enumerate(endpoints):
                    policy_request=LaunchRequest(f'ovlab-policy-{rank}' if rollout else 'ovlab-policy', policy_artifact,
                        ('ovlab','deploy','serve','/opt/ovlab/configs/.ovlab-policy-service.yaml',
                         '--host',peer.host,'--port',str(peer.port),'--persistent'),policy_needs,common,peer,'host',
                        gpu_device=devices[rank] if policy_needs.gpu else None)
                    policies.append(bind_job(policy_request, environment=job_environment, binding=policy_binding))
            checked=run_job(validation,environment=job_environment,binding=benchmark_binding,stdout=sys.stderr)
            receipts['compatibility']=checked.receipt
            if checked.returncode: raise EvaluationDeploymentError('engine worker compatibility validation failed')
            before=self._run_directories(runs,scope)
            evaluated = _try_assembly(rollout, benchmark_request, policies, job_environment, benchmark_binding)
            if evaluated is None and rollout:
                require_worker_placement(self._benchmark(plan), worker_count=len(endpoints), gpu=benchmark_needs.gpu)
            with ExitStack() as stack:
                services = []
                if evaluated is not None:
                    receipts['offline_assembly'] = True
                elif policies:
                    import socket
                    for peer in endpoints:
                        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
                            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                            try: probe.bind((peer.host,peer.port))
                            except OSError as exc: raise ExecutionCompatibilityError('managed policy endpoint is already in use') from exc
                    for engine, request, manager in policies:
                        services.append(stack.enter_context(manager.start(engine,request,stdout=sys.stderr,stderr=sys.stderr)))
                    for service, (_, request, manager) in zip(services, policies, strict=True):
                        manager.ready(service, request.endpoint)
                else:
                    from .execution_backend import check_endpoint
                    for peer in endpoints:
                        check_endpoint(peer)
                if evaluated is None:
                    evaluated=run_job(benchmark_request,environment=job_environment,binding=benchmark_binding,stdout=sys.stderr,stderr=sys.stderr)
                receipts['benchmark']=evaluated.receipt
                if any(service.process.poll() is not None for service in services):
                    raise ExecutionCompatibilityError('managed policy exited before benchmark completion')
            if services:
                if rollout:
                    receipts['policies'] = [service.receipt() for service in services]
                else:
                    receipts['policy'] = services[0].receipt()
            if evaluated.returncode: raise EvaluationDeploymentError(f'benchmark engine failed with exit code {evaluated.returncode}')
            if rollout:
                run = rollout.completed_run(scope.runs_root(runs, 'evaluate') if scope else runs / 'evaluate')
            else:
                new=sorted(self._run_directories(runs,scope)-before)
                if len(new)!=1: raise EvaluationDeploymentError('completed benchmark must create exactly one canonical run')
                run=new[0]
            gpu_locks.close()
            from .wandb_tracking import track_run
            tracking=track_run('eval',run,self.environment)
            # Reporting remains a separate immutable batch job; its engine is independently selected.
            from .report_requests import report_request
            report_env={**self.environment,'OVLAB_RUNS_ROOT':str(runs),'OVLAB_EXPORTS_ROOT':str(exports)}
            if report:
                selection,execution=report
                report_env.update(OVLAB_REPORT_SELECTION=json.dumps(selection.document()),OVLAB_REPORT_EXECUTION=json.dumps(execution),
                                  OVLAB_REPORTING_IMAGE=execution['report']['image_id'])
            request=report_request(self.repository_root,['report','publish',str(run),'--config',plan.reporting_config,
                '--report-enabled','true' if plan.reporting_enabled else 'false','--json'],environment=report_env)
            published=run_job(request,environment=report_env,stdout=sys.stderr,stderr=sys.stderr)
            receipts['report']=published.receipt
            if published.returncode: raise EvaluationDeploymentError(f'canonical run remains at {run}; reporting job failed')
        from ovlab_core.artifact_identity import atomic_json
        # Operational receipts are derived artifacts, never additions to canonical runs.
        receipt_root=exports/'execution';receipt_root.mkdir(parents=True,exist_ok=True)
        receipt = receipt_root / (run.name + '.json')
        if not (rollout and receipt.exists()):
            atomic_json(receipt, receipts, mode=0o644)
        return {'deployment':'engines','status':'completed','cleanup':'completed','run_path':str(run),
                'new_run_paths':[str(run)],'project_name':plan.project_name,'experiment':plan.experiment,
                'profile':plan.profile,'renderer':plan.renderer,'quantization':plan.quantization,
                'checkpoint':checkpoint.as_dict(),'metric_execution':metrics,'execution_jobs':receipts,
                **({'tracking':tracking} if tracking is not None else {}),
                'config_bundle':bundle.summary(),'side_effects_performed':True,
                'postprocessing':{'status':'completed','canonical_run_modified':False,'run_id':run.name}}

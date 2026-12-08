"""Explicit site resources and scheduler GPU allocation for managed jobs."""
from dataclasses import replace
import hashlib
from pathlib import Path
import re

from ovlab_execution_sdk import ExecutionCompatibilityError, RuntimeMount
from ovlab_execution_sdk.contracts import gpu_device_list


def verify_site_mounts(site):
    for row in (site or {}).get('mounts', []):
        path = Path(row['source'])
        if not path.is_file() or path.stat().st_size > 1024 * 1024 or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ExecutionCompatibilityError(f'site mount file is missing or differs from SHA256: {path}')


def bind_site(request, engine, environment):
    site = {}
    profile = environment.get('OVLAB_LOCAL_PROFILE')
    if profile:
        from .strict_yaml import load
        document = load(profile)
        site = document.get('execution', {}).get('ovlab', {})
        if not isinstance(site, dict) or set(site) - {'apptainer'}:
            raise ExecutionCompatibilityError('local execution.ovlab supports only apptainer site settings')
    config = site.get('apptainer', {}) if engine == 'apptainer' and request.requirements.gpu else {}
    if not isinstance(config, dict) or set(config) - {'mounts', 'environment'}:
        raise ExecutionCompatibilityError('invalid Apptainer site settings')
    variables = config.get('environment', {})
    mounts = config.get('mounts', [])
    if not isinstance(variables, dict) or not isinstance(mounts, list):
        raise ExecutionCompatibilityError('site environment and mounts must be a mapping and list')
    from .plugin_mounts import validate_runtime_environment
    validate_runtime_environment(variables)
    if set(variables) & (set(request.environment) | set(request.requirements.environment)):
        raise ExecutionCompatibilityError('site environment conflicts with job environment')
    if set(variables) & {'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES'}:
        raise ExecutionCompatibilityError('site settings cannot override GPU allocation')
    additions, evidence = [], []
    for row in mounts:
        if not isinstance(row, dict) or set(row) != {'source', 'target', 'sha256'}:
            raise ExecutionCompatibilityError('site mounts require source, target and sha256')
        source, target, digest = row['source'], row['target'], row['sha256']
        if not isinstance(source, str) or not Path(source).is_absolute() or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ExecutionCompatibilityError('site mount requires an absolute source and SHA256')
        try:
            additions.append(RuntimeMount(source, target))
        except (TypeError, ValueError) as exc:
            raise ExecutionCompatibilityError(f'invalid site mount: {exc}') from exc
        evidence.append(dict(row))
    verify_site_mounts({'mounts': evidence})
    try:
        needs = replace(request.requirements, mounts=(*request.requirements.mounts, *additions))
        request = replace(request, requirements=needs, environment={**request.environment, **variables})
    except ValueError as exc:
        raise ExecutionCompatibilityError(f'invalid site resources: {exc}') from exc
    return request, {'mounts': evidence, 'environment': dict(variables)} if config else None


def bind_slurm_gpu(request, engine, environment):
    if not request.requirements.gpu or not environment.get('SLURM_JOB_ID'):
        return request, None
    if engine != 'apptainer':
        raise ExecutionCompatibilityError('GPU execution inside Slurm requires the Apptainer engine')
    try:
        devices = gpu_device_list(environment.get('CUDA_VISIBLE_DEVICES', ''))
    except ValueError as exc:
        raise ExecutionCompatibilityError('Slurm GPU allocation requires a valid CUDA_VISIBLE_DEVICES list') from exc
    requested = request.gpu_device or '0'
    selected_devices = []
    for device in gpu_device_list(requested):
        if device.isdecimal():
            index = int(device)
            if index >= len(devices):
                raise ExecutionCompatibilityError('requested GPU index is outside the Slurm allocation')
            selected_devices.append(devices[index])
        elif device in devices:
            selected_devices.append(device)
        else:
            raise ExecutionCompatibilityError('requested GPU UUID is outside the Slurm allocation')
    if len(set(selected_devices)) != len(selected_devices):
        raise ExecutionCompatibilityError('GPU selectors resolve to the same Slurm device')
    selected = ','.join(selected_devices)
    return replace(request, gpu_device=selected), {'visible_devices': list(devices), 'requested': requested, 'selected': selected}

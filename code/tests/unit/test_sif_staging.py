"""Small inert stand-ins exercise node-local I/O without starting a container."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from ovlab_benchctl.execution_engines import ApptainerEngine, ExecutionEngines
from ovlab_benchctl.execution_jobs import bind_job
from ovlab_execution_sdk import Artifact, ExecutionCompatibilityError, LaunchRequest, RuntimeMount, RuntimeRequirements


@pytest.fixture
def image(tmp_path, monkeypatch):
    monkeypatch.setattr(ApptainerEngine, 'available', lambda self: True)
    source = tmp_path / 'fixture.sif'
    source.write_bytes(b'original')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return LaunchRequest('test', Artifact('sif', str(source), digest), ('true',), network='host')


def run(image, environment, runner=lambda args, **kw: Path(args[-2])):
    return ExecutionEngines().run('apptainer', image, environment=environment, runner=runner)


def test_managed_job_receipt_preserves_pinned_source(tmp_path, image):
    environment = {'SLURM_JOB_ID': '92', 'SLURM_TMPDIR': str(tmp_path), 'OVLAB_SIF_CACHE': 'job'}
    name, bound, manager = bind_job(image, environment=environment, binding={'engine': 'apptainer'})
    launched = []

    def fixture(args, **kw):
        launched.append((args, kw['env']))
        return subprocess.Popen(['/bin/true'], **kw)

    manager.popen = fixture
    receipt = manager.run(name, bound)
    args, env = launched.pop()
    actual = Path(args[-2])
    assert actual.parent == tmp_path / f'ovlab-sif-{os.getuid()}-92'
    assert actual.read_bytes() == b'original'
    assert not actual.stat().st_mode & 0o222
    assert receipt['artifact_runtime']['path'] == str(actual)
    assert receipt['artifact']['reference'] == image.artifact.reference
    assert json.loads(env['APPTAINERENV_OVLAB_EXECUTION_BACKEND'])['artifact'] == receipt['artifact']


def test_concurrent_reuse_reads_shared_image_once(tmp_path, image, monkeypatch):
    source = Path(image.artifact.reference)
    environment = {'OVLAB_SIF_CACHE': str(tmp_path / 'local')}
    reads = []
    original = Path.open
    raw_open = os.open

    def track(path, *args, **kwargs):
        if path == source:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', track)

    def track_raw(path, *args, **kwargs):
        if path == source:
            reads.append(path)
        return raw_open(path, *args, **kwargs)

    monkeypatch.setattr(os, 'open', track_raw)
    with ThreadPoolExecutor(max_workers=4) as executor:
        targets = list(executor.map(lambda _: run(image, environment), range(8)))
    assert len(set(targets)) == 1
    assert reads == [source]
    assert targets[0] != source
    assert run(image, {}) == source
    assert len(reads) == 3  # Uncached paths retain their pre/post reads.


def test_changed_shared_source_cannot_reuse_copy(tmp_path, image):
    cache = tmp_path / 'local'
    environment = {'OVLAB_SIF_CACHE': str(cache)}
    original = run(image, environment)
    source = Path(image.artifact.reference)
    bad = tmp_path / 'replacement.sif'
    bad.write_bytes(b'tampered')
    os.utime(bad, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns))
    bad.replace(source)
    with pytest.raises(ExecutionCompatibilityError, match='sha256'):
        run(image, environment, lambda *a, **k: pytest.fail('launched'))
    assert original.read_bytes() == b'original'
    assert all(f.suffix in ('.sif', '.lock') for f in cache.iterdir())


def test_tampered_copy_rejected_before_launch(tmp_path, image):
    environment = {'OVLAB_SIF_CACHE': str(tmp_path / 'local')}
    local = run(image, environment)
    local.chmod(0o600)
    local.write_bytes(b'tampered')
    local.chmod(0o400)
    with pytest.raises(ExecutionCompatibilityError, match='sha256'):
        run(image, environment, lambda *a, **k: pytest.fail('launched'))
    assert Path(image.artifact.reference).read_bytes() == b'original'


@pytest.mark.parametrize('which', ['local', 'source'])
def test_change_during_launch_is_detected(tmp_path, image, which):
    def mutate(args, **kw):
        target = Path(args[-2]) if which == 'local' else Path(image.artifact.reference)
        target.chmod(0o600)
        target.write_bytes(b'tampered')

    with pytest.raises(ExecutionCompatibilityError, match='source changed|sha256'):
        run(image, {'OVLAB_SIF_CACHE': str(tmp_path / 'local')}, mutate)


def test_unsafe_paths_and_cache_mounted_writable_are_rejected(tmp_path, image):
    private = tmp_path / 'private'
    private.mkdir(mode=0o700)
    alias = tmp_path / 'alias'
    alias.symlink_to(private)
    public = tmp_path / 'shared'
    public.mkdir()
    public.chmod(0o755)
    for value in ('job', 'relative', str(alias), str(alias / 'cache'), str(public)):
        with pytest.raises(ExecutionCompatibilityError, match='OVLAB_SIF_CACHE'):
            run(image, {'OVLAB_SIF_CACHE': value})
    public.chmod(0o777)
    with pytest.raises(ExecutionCompatibilityError, match='unsafe writable parent'):
        run(image, {'OVLAB_SIF_CACHE': str(public / 'cache')})
    needs = RuntimeRequirements(mounts=(RuntimeMount(str(tmp_path), '/results', read_only=False),))
    with pytest.raises(ExecutionCompatibilityError, match='writable'):
        run(replace(image, requirements=needs), {'OVLAB_SIF_CACHE': str(private)})
    link = tmp_path / 'bad.sif'
    link.symlink_to(image.artifact.reference)
    with pytest.raises(ExecutionCompatibilityError, match='symlink'):
        run(replace(image, artifact=replace(image.artifact, reference=str(link))),
            {'OVLAB_SIF_CACHE': str(private)})


def test_broken_cache_link_never_overwrites_its_target(tmp_path, image):
    cache = tmp_path / 'cache'
    environment = {'OVLAB_SIF_CACHE': str(cache)}
    local = run(image, environment)
    other = tmp_path / 'unrelated'
    local.unlink()
    local.symlink_to(other)
    with pytest.raises(ExecutionCompatibilityError, match='symlink'):
        run(image, environment)
    assert local.is_symlink() and not other.exists()


def test_interrupted_publication_cleans_private_temporary(tmp_path, image, monkeypatch):
    cache = tmp_path / 'cache'

    def fail(*args):
        raise OSError('disk full')

    monkeypatch.setattr(os, 'fsync', fail)
    with pytest.raises(ExecutionCompatibilityError, match='disk full'):
        run(image, {'OVLAB_SIF_CACHE': str(cache)})
    assert [p.suffix for p in cache.iterdir()] == ['.lock']
    assert Path(image.artifact.reference).read_bytes() == b'original'

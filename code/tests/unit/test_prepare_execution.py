"""Preparation pins immutable inputs; execution cannot repair corrupt artifacts."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ovlab_benchctl.execution_artifacts import ExecutionArtifacts
from ovlab_benchctl.execution_engines import ApptainerEngine
from ovlab_benchctl.prepare_execution import prepare_execution_images
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError


def preparation(monkeypatch):
    calls = []
    identifier = 'sha256:' + 'a' * 64
    labels = {'io.github.ovlab.role': 'fixture', 'io.github.ovlab.module-artifact.sha256': 'b' * 64}
    monkeypatch.setattr(ApptainerEngine, 'available', lambda *_: True)
    monkeypatch.setattr(ApptainerEngine, 'inspect_labels', lambda *_: labels)

    def runner(command, **kwargs):
        calls.append(command)
        if command[:3] == ['docker', 'image', 'inspect']:
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                'Id': identifier, 'Config': {'Labels': labels, 'User': '10001:10001'},
                'RepoTags': ['fixture:local', 'fixture:other']}))
        if command[:2] == ['docker', 'save']:
            Path(command[3]).write_bytes(b'OCI archive')
        elif command[1] == 'build':
            Path(command[-2]).write_bytes(b'pinned SIF')
        else:
            pytest.fail(f'unexpected preparation command: {command}')
        return SimpleNamespace(returncode=0)

    return runner, calls, identifier


@pytest.mark.parametrize('compression', ['gzip', 'zstd'])
def test_prepare_exports_immutable_id_and_reuses_verified_sif(tmp_path, monkeypatch, compression):
    runner, calls, identifier = preparation(monkeypatch)
    result = prepare_execution_images(['fixture:local'], tmp_path, runner=runner, compression=compression)
    assert next(cmd for cmd in calls if cmd[:2] == ['docker', 'save'])[-1] == identifier
    conversion=next(cmd for cmd in calls if cmd[1]=='build')
    assert '-comp '+compression in conversion[conversion.index('--mksquashfs-args')+1]
    artifacts = ExecutionArtifacts(result['catalog'], result['sha256'])
    assert artifacts.inspect('fixture:other')['id'] == identifier
    assert artifacts.artifact(identifier).sha256 == hashlib.sha256(b'pinned SIF').hexdigest()
    calls.clear()
    repeated = prepare_execution_images([identifier], tmp_path, runner=runner,
                                         compression='gzip' if compression=='zstd' else 'zstd')
    assert repeated['sha256'] != result['sha256']  # explicit ID is an additional alias
    assert all(cmd[:3] == ['docker', 'image', 'inspect'] for cmd in calls)
    assert ExecutionArtifacts(repeated['catalog'], repeated['sha256']).resolve('fixture:local')[0] == identifier
    assert ExecutionArtifacts(repeated['catalog'], repeated['sha256']).artifact(identifier).sha256 == artifacts.artifact(identifier).sha256


def test_preparation_does_not_replace_a_corrupt_cached_sif(tmp_path, monkeypatch):
    runner, calls, identifier = preparation(monkeypatch)
    result = prepare_execution_images(['fixture:local'], tmp_path, runner=runner)
    path = Path(ExecutionArtifacts(result['catalog'], result['sha256']).artifact(identifier).reference)
    path.chmod(0o644)
    path.write_bytes(b'corrupt')
    calls.clear()
    with pytest.raises(ValueError, match='pinned sha256'):
        prepare_execution_images(['fixture:local'], tmp_path, runner=runner)
    assert len(calls) == 1
    assert path.read_bytes() == b'corrupt'


def test_dry_run_needs_no_daemon_and_rejects_option_injection(tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('dry run must not invoke a runtime')
    result = prepare_execution_images(['fixture:local'], tmp_path, runner=forbidden, dry_run=True)
    assert result['side_effects_performed'] is False
    assert not list(tmp_path.iterdir())
    with pytest.raises(ConfigReferenceError, match='invalid execution image'):
        prepare_execution_images(['--help'], tmp_path, runner=forbidden)

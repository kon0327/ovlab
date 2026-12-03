"""Prepared image lookup is closed over pinned SIFs, with no Docker fallback."""
import hashlib
import json
from pathlib import Path

import pytest
from ovlab_benchctl.execution_artifacts import ExecutionArtifacts, artifact_scope
from ovlab_benchctl.execution_engines import ApptainerEngine
from ovlab_benchctl.module_execution import _inspect_image
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError


def catalog(tmp_path):
    image='sha256:'+'a'*64
    path=tmp_path/'image.sif';path.write_bytes(b'fixture')
    labels={'io.github.ovlab.role':'benchmark','io.github.ovlab.module-artifact.sha256':'b'*64}
    document={'schema_version':'ovlab.execution-artifacts/v1','engine':'apptainer','executable':'apptainer','network':'host',
        'images':{image:{'path':'image.sif','sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'labels':labels,'runtime_user':'10001:10001'}},
        'aliases':{'fixture:local':image}}
    manifest=tmp_path/'catalog.json';manifest.write_text(json.dumps(document))
    return manifest,hashlib.sha256(manifest.read_bytes()).hexdigest(),image,labels


def test_image_metadata_and_module_lock_are_checked_without_docker(tmp_path,monkeypatch):
    path,sha,image,labels=catalog(tmp_path)
    monkeypatch.setattr(ApptainerEngine,'inspect_labels',lambda *_:labels)
    def forbidden(*args,**kwargs): pytest.fail('prepared runtime must never invoke Docker')
    with artifact_scope({'OVLAB_EXECUTION_ARTIFACTS':str(path),'OVLAB_EXECUTION_ARTIFACTS_SHA256':sha}):
        assert _inspect_image('fixture:local',forbidden,required=True)=={'id':image,'labels':labels}
        with pytest.raises(ConfigReferenceError,match='not prepared'):
            _inspect_image('missing:local',forbidden)


def test_catalog_pin_and_sif_pin_are_independent(tmp_path,monkeypatch):
    path,sha,_,labels=catalog(tmp_path)
    with pytest.raises(ConfigCompatibilityError,match='catalog differs'):
        ExecutionArtifacts(path,'f'*64)
    prepared=ExecutionArtifacts(path,sha)
    (tmp_path/'image.sif').write_bytes(b'altered')
    with pytest.raises(ValueError,match='pinned sha256'):
        prepared.inspect('fixture:local')


def test_sif_metadata_cannot_change_module_identity(tmp_path,monkeypatch):
    path,sha,_,_=catalog(tmp_path)
    monkeypatch.setattr(ApptainerEngine,'inspect_labels',lambda *_:{'io.github.ovlab.role':'other'})
    with pytest.raises(ConfigCompatibilityError,match='metadata differs'):
        ExecutionArtifacts(path,sha).inspect('fixture:local')


def test_catalog_documents_do_not_mutate_shared_cached_identity(tmp_path,monkeypatch):
    path,sha,image,labels=catalog(tmp_path)
    prepared=ExecutionArtifacts(path,sha)
    exported=prepared.document;exported['aliases']['fixture:local']='different'
    _,row=prepared.resolve(image);row['labels']['io.github.ovlab.role']='different'
    assert prepared.resolve('fixture:local')[1]['labels']==labels

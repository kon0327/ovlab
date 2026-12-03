"""Explicit OCI-to-SIF preparation; no build or pull takes place at execution."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from .errors import ConfigCompatibilityError, ConfigReferenceError
from .execution_artifacts import SCHEMA, canonical
from .execution_engines import ApptainerEngine, _digest
from ovlab_execution_sdk import Artifact


@contextmanager
def _locked(path):
    if path.is_symlink():
        raise ConfigReferenceError('execution cache lock cannot be a symlink')
    with path.open('a+b') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def _origin(reference, runner):
    result=runner(['docker','image','inspect','--format','{{json .}}',reference],
                  capture_output=True,text=True,check=False)
    if result.returncode:
        raise ConfigReferenceError(f'prepare the OCI image explicitly before SIF conversion: {reference}')
    try:
        value=json.loads(result.stdout)
        identifier=value['Id'];labels=value['Config'].get('Labels') or {};user=value['Config'].get('User') or '0'
        from .execution_artifacts import _IMAGE
        tags = value.get('RepoTags') or []
        if (not isinstance(identifier,str) or not _IMAGE.fullmatch(identifier)
                or not isinstance(labels,dict)
                or any(not isinstance(key,str) or not isinstance(item,str) for key,item in labels.items())
                or not isinstance(user,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)?',user)
                or not isinstance(tags,list)
                or any(not isinstance(tag,str) or not tag or tag.startswith('-') or '\0' in tag for tag in tags)):
            raise ValueError('invalid OCI metadata')
    except (ValueError,KeyError,TypeError) as exc:
        raise ConfigCompatibilityError('cannot identify immutable OCI conversion input') from exc
    return identifier,labels,user,tags


def _verify_labels(engine, artifact, labels):
    engine.verify_artifact(artifact)
    actual=engine.inspect_labels(artifact)
    expected={key:value for key,value in labels.items()
              if key.startswith(('io.github.ovlab.','org.opencontainers.image.'))}
    if any(actual.get(key)!=value for key,value in expected.items()):
        raise ConfigCompatibilityError('converted SIF does not preserve the selected OCI/module build metadata')


def prepare_execution_images(references, output_root, *, executable='apptainer', reuse=None,
                             runner=subprocess.run, dry_run=False, compression='gzip'):
    if compression not in {'gzip', 'zstd'}:
        raise ConfigReferenceError('execution compression must be gzip or zstd')
    if isinstance(references,(str,bytes)):
        raise ConfigReferenceError('execution images must be a sequence of explicit image references')
    references=tuple(references)
    if any(not isinstance(ref,str) or not ref or ref.startswith('-') or '\0' in ref for ref in references):
        raise ConfigReferenceError('invalid execution image reference')
    references=tuple(dict.fromkeys(references))
    if not references:
        raise ConfigReferenceError('select at least one OCI image to prepare')
    root=Path(output_root).expanduser().absolute()
    if root.is_symlink(): raise ConfigReferenceError('execution cache cannot be a symlink')
    if dry_run:
        return {'engine':'apptainer','images':list(references),'output':str(root),
                'network':'host','compression_for_new_images':compression,'side_effects_performed':False}
    engine=ApptainerEngine(executable)
    if not engine.available(): raise ConfigReferenceError('Apptainer is unavailable for explicit SIF preparation')
    root.mkdir(parents=True,exist_ok=True)
    objects=root/'objects'
    if objects.is_symlink(): raise ConfigReferenceError('execution object directory cannot be a symlink')
    objects.mkdir(exist_ok=True)
    images,aliases={},{}
    for reference in references:
        identifier,labels,user,tags=_origin(reference,runner)
        name=identifier.split(':',1)[1]
        target=objects/(name+'.sif');metadata=objects/(name+'.json')
        with _locked(objects/(name+'.lock')):
            if target.is_symlink() or metadata.is_symlink():
                raise ConfigReferenceError('execution cache artifacts cannot be symlinks')
            if target.exists() and metadata.exists():
                try:
                    row=json.loads(metadata.read_text())
                except ValueError as exc:
                    raise ConfigCompatibilityError('invalid execution cache metadata') from exc
                if (not isinstance(row,dict) or set(row)!={'path','sha256','labels','runtime_user'}
                        or row.get('labels')!=labels or row.get('path')!=f'objects/{name}.sif'
                        or row.get('runtime_user')!=user or not isinstance(row.get('sha256'),str)
                        or not re.fullmatch(r'[0-9a-f]{64}',row['sha256'])):
                    raise ConfigCompatibilityError('cached SIF origin differs from the selected OCI image')
                _verify_labels(engine,Artifact('sif',str(target),row['sha256']),labels)
            else:
                if target.exists() or metadata.exists():
                    raise ConfigCompatibilityError('incomplete execution cache entry; preserve/remove it explicitly')
                with tempfile.TemporaryDirectory(prefix='.prepare-',dir=objects) as temporary:
                    temporary=Path(temporary);sif=temporary/'image.sif'
                    existing=(reuse or {}).get(reference) or (reuse or {}).get(identifier)
                    if existing:
                        existing=Path(existing)
                        if not existing.is_file() or existing.is_symlink():
                            raise ConfigReferenceError('reused SIF must be a regular file')
                        shutil.copyfile(existing,sif)
                    else:
                        # Export by immutable ID; mutable tag races cannot replace conversion input.
                        archive=temporary/'image.tar'
                        exported=runner(['docker','save','--output',str(archive),identifier],check=False)
                        if exported.returncode: raise ConfigCompatibilityError('immutable OCI export failed')
                        squashfs_args='-processors 4 -comp '+compression
                        if compression=='zstd': squashfs_args+=' -Xcompression-level 3'
                        converted=runner([engine.executable,'build','--disable-cache','--mksquashfs-args',squashfs_args,
                                          str(sif),'docker-archive:'+str(archive)],check=False,stdout=sys.stderr)
                        if converted.returncode: raise ConfigCompatibilityError('OCI-to-SIF conversion failed')
                    digest=_digest(sif)
                    _verify_labels(engine,Artifact('sif',str(sif),digest),labels)
                    row={'path':f'objects/{name}.sif','sha256':digest,'labels':labels,'runtime_user':user}
                    sif.chmod(0o444);sif.replace(target)
                    metadata.write_bytes(canonical(row)+b'\n');metadata.chmod(0o444)
            images[identifier]=row
            aliases[reference]=identifier
            for tag in tags:
                if tag in aliases and aliases[tag]!=identifier:
                    raise ConfigCompatibilityError('an OCI alias changed during execution artifact preparation')
                aliases[tag]=identifier
    document={'schema_version':SCHEMA,'engine':'apptainer','executable':str(executable),'network':'host',
              'images':images,'aliases':aliases}
    manifest=root/'execution-artifacts.json'
    if manifest.is_symlink(): raise ConfigReferenceError('execution artifact manifest cannot be a symlink')
    with tempfile.NamedTemporaryFile(dir=root,prefix='.manifest-',delete=False) as stream:
        temporary=Path(stream.name)
        try:
            payload=canonical(document)+b'\n';stream.write(payload);stream.flush()
            import os
            os.fsync(stream.fileno())
            temporary.chmod(0o444);temporary.replace(manifest)
        finally: temporary.unlink(missing_ok=True)
    return {'engine':'apptainer','catalog':str(manifest),'sha256':hashlib.sha256(payload).hexdigest(),
            'image_count':len(images),'network':'host','side_effects_performed':True}

"""Pinned execution artifacts; runtime inspection never needs a Docker daemon."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re

from ovlab_execution_sdk import Artifact
from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .execution_engines import ApptainerEngine, _digest

SCHEMA = 'ovlab.execution-artifacts/v1'
_UNSET = object()
_CATALOG = ContextVar('execution_artifacts', default=_UNSET)
_IMAGE = re.compile(r'sha256:[0-9a-f]{64}\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class ExecutionArtifacts:
    def __init__(self, path, sha256):
        source = Path(path).expanduser()
        if source.is_symlink():
            raise ConfigReferenceError('execution artifact catalog cannot be a symlink')
        self.path = source.resolve()
        if not isinstance(sha256, str) or not _SHA.fullmatch(sha256):
            raise ConfigSchemaError('execution artifact catalog requires its pinned SHA-256')
        if not self.path.is_file() or self.path.is_symlink():
            raise ConfigReferenceError('execution artifact catalog must be a regular file')
        payload = self.path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ConfigCompatibilityError('execution artifact catalog differs from its pinned SHA-256')
        try:
            document = json.loads(payload)
        except ValueError as exc:
            raise ConfigSchemaError('invalid execution artifact catalog JSON') from exc
        if (not isinstance(document, dict) or set(document) != {'schema_version','engine','executable','network','images','aliases'}
                or document['schema_version'] != SCHEMA or document['engine'] != 'apptainer'
                or document['network'] != 'host' or not isinstance(document['images'], dict)
                or not isinstance(document['aliases'], dict)):
            raise ConfigSchemaError('invalid execution artifact catalog fields; Apptainer requires explicit host networking')
        self.engine = ApptainerEngine(document['executable'])
        for identifier, row in document['images'].items():
            if not isinstance(identifier, str) or not _IMAGE.fullmatch(identifier):
                raise ConfigSchemaError('execution artifact origin must be an immutable OCI image ID')
            if (not isinstance(row, dict) or set(row) != {'path','sha256','labels','runtime_user'}
                    or not isinstance(row['path'], str) or not row['path']
                    or PurePosixPath(row['path']).is_absolute() or '..' in PurePosixPath(row['path']).parts
                    or '\\' in row['path'] or not isinstance(row['sha256'], str) or not _SHA.fullmatch(row['sha256'])
                    or not isinstance(row.get('runtime_user'),str) or not re.fullmatch(r'[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)?',row['runtime_user'])
                    or not isinstance(row['labels'], dict)
                    or any(not isinstance(k,str) or not isinstance(v,str) for k,v in row['labels'].items())):
                raise ConfigSchemaError('invalid prepared SIF identity/labels')
        if any(not isinstance(alias,str) or not alias or alias.startswith('-') or '\0' in alias
               or not isinstance(identifier,str) or identifier not in document['images'] for alias,identifier in document['aliases'].items()):
            raise ConfigSchemaError('execution aliases must resolve within the frozen artifact catalog')
        self._document = document
        self.sha256 = sha256
        self._verified = {}

    @property
    def document(self):
        return deepcopy(self._document)

    def resolve(self, reference):
        identifier = self._document['aliases'].get(reference, reference)
        if identifier not in self._document['images']:
            raise ConfigReferenceError(f'execution image was not prepared: {reference}; prepare it on the build host')
        return identifier, deepcopy(self._document['images'][identifier])

    def artifact(self, reference):
        _, row = self.resolve(reference)
        path = self.path.parent / row['path']
        current = self.path.parent
        for part in PurePosixPath(row['path']).parts:
            current /= part
            if current.is_symlink():
                raise ConfigReferenceError('prepared SIF path cannot contain symlinks')
        if not path.resolve().is_relative_to(self.path.parent):
            raise ConfigReferenceError('prepared SIF escapes its catalog')
        return Artifact('sif', str(path), row['sha256'])

    def inspect(self, reference):
        identifier, row = self.resolve(reference)
        artifact = self.artifact(reference)
        path = Path(artifact.reference)
        try:
            stat = path.stat()
        except OSError as exc:
            raise ConfigReferenceError(f'prepared SIF is missing: {path}') from exc
        fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self._verified.get(identifier) != fingerprint:
            self.engine.verify_artifact(artifact)
            actual = self.engine.inspect_labels(artifact)
            expected = {key:value for key,value in row['labels'].items()
                        if key.startswith(('io.github.ovlab.', 'org.opencontainers.image.'))}
            if any(actual.get(key) != value for key,value in expected.items()):
                raise ConfigCompatibilityError('prepared SIF metadata differs from its recorded OCI origin')
            self._verified[identifier] = fingerprint
        return {'id':identifier, 'labels':deepcopy(row['labels'])}


@lru_cache(maxsize=8)
def _load(path, sha256, modified_ns, changed_ns, size):
    return ExecutionArtifacts(path, sha256)


def from_environment(environment=None):
    selected = _CATALOG.get()
    if environment is None and selected is not _UNSET:
        return selected
    values = os.environ if environment is None else environment
    path = values.get('OVLAB_EXECUTION_ARTIFACTS')
    if not path:
        if values.get('OVLAB_EXECUTION_ARTIFACTS_SHA256'):
            raise ConfigSchemaError('execution artifact SHA requires a catalog path')
        return None
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ConfigReferenceError('execution artifact catalog cannot be a symlink')
    path = path.resolve()
    if not path.is_file():
        raise ConfigReferenceError(f'execution artifact catalog is missing: {path}')
    stat = path.stat()
    return _load(str(path), values.get('OVLAB_EXECUTION_ARTIFACTS_SHA256'), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


@contextmanager
def artifact_scope(environment):
    if environment is None:
        yield
        return
    token = _CATALOG.set(from_environment(environment))
    try:
        yield
    finally:
        _CATALOG.reset(token)

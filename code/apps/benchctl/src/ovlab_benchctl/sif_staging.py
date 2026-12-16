"""Private, node-local copies for pinned SIFs. Never change the source catalog."""
from dataclasses import replace
import fcntl
import hashlib
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

from ovlab_execution_sdk import ExecutionCompatibilityError


def _cache_directory(environment, mounts):
    value = environment['OVLAB_SIF_CACHE']
    if value == 'job':
        job = environment.get('SLURM_JOB_ID', '')
        scratch = environment.get('SLURM_TMPDIR') or environment.get('TMPDIR')
        if not job.isdecimal() or not scratch:
            raise ExecutionCompatibilityError('OVLAB_SIF_CACHE=job requires SLURM_JOB_ID and SLURM_TMPDIR or TMPDIR')
        value = Path(scratch) / f'ovlab-sif-{os.getuid()}-{job}'
    directory = Path(value)
    if not directory.is_absolute() or directory.resolve() != directory:
        raise ExecutionCompatibilityError('OVLAB_SIF_CACHE requires an absolute path without symlinks or traversal')
    # Singularity opens the image by pathname after verification. A writable
    # non-sticky ancestor would let another user replace a private directory.
    for parent in directory.parents:
        mode = parent.lstat().st_mode
        if mode & 0o022 and not mode & stat.S_ISVTX:
            raise ExecutionCompatibilityError('OVLAB_SIF_CACHE has an unsafe writable parent')
    for mount in mounts:
        if not mount.read_only:
            path = Path(mount.source).resolve()
            if directory.is_relative_to(path) or path.is_relative_to(directory):
                raise ExecutionCompatibilityError('SIF cache cannot overlap a writable container mount')
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ExecutionCompatibilityError('OVLAB_SIF_CACHE must be a private directory owned by the current user (0700)')
    return directory


def _fingerprint(source):
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ExecutionCompatibilityError('SIF source must be a regular file, not a symlink')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _copy_verified(source, target, sha256):
    checksum = hashlib.sha256()
    with NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(block)
                    out.write(block)
            if checksum.hexdigest() != sha256:
                raise ExecutionCompatibilityError('SIF differs from its pinned sha256 during staging')
            out.flush()
            os.fchmod(out.fileno(), 0o400)
            os.fsync(out.fileno())
            os.link(temporary, target)  # Atomic, and never replace someone else's entry.
        finally:
            temporary.unlink(missing_ok=True)


def stage_sif(request, environment):
    """Reuse only an unchanged source. The launch still hashes the local image twice."""
    artifact = request.artifact
    source = Path(artifact.reference)
    try:
        directory = _cache_directory(environment, request.requirements.mounts)
        original = _fingerprint(source)
        stamp = hashlib.sha256(repr(original).encode()).hexdigest()
        target = directory / f'{artifact.sha256}-{stamp}.sif'
        # Serialize just the cold copy, never the processes using the same image.
        lock = directory / f'{artifact.sha256}.lock'
        with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'r+b') as handle:
            info = os.fstat(handle.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077):
                raise ExecutionCompatibilityError('invalid private SIF cache lock')
            fcntl.flock(handle, fcntl.LOCK_EX)
            if target.is_symlink():
                raise ExecutionCompatibilityError('SIF cache entry cannot be a symlink')
            if not target.exists():
                _copy_verified(source, target, artifact.sha256)
            info = target.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
                    or info.st_mode & 0o377 or info.st_size != original[2]):
                raise ExecutionCompatibilityError('invalid private SIF cache entry')
    except (OSError, RuntimeError) as exc:
        raise ExecutionCompatibilityError(f'cannot stage SIF from {source}: {exc}') from exc

    def check_source():
        try:
            if _fingerprint(source) != original:
                raise ExecutionCompatibilityError('SIF source changed during staged execution')
        except OSError as exc:
            raise ExecutionCompatibilityError(f'cannot verify staged SIF source: {exc}') from exc

    return replace(artifact, reference=str(target)), check_source

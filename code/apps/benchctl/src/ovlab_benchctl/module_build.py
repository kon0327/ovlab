"""Compose selected module wheels over an immutable execution-role image.

The same recipe serves metric evaluation, metric recomputation and reporting.
It installs at build time only; workers retain verified control sources and do
not need the host project, Git, pip invocation or network acquisition at runtime.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .module_artifacts import _bounded, _canonical, verify_module_artifact

MODULE_BUILD_SCHEMA = "ovlab.module-image/v1"
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REPO_DIGEST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}\Z")
_REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*\Z")
_USER = re.compile(r"[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)?\Z")
_PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9][A-Za-z0-9_.+!-]*\Z")
_HASH = re.compile(r"--hash=sha256:[0-9a-f]{64}\Z")


def _requirements(path):
    """Accept a deliberately bounded, fully pinned wheel requirement format.

    Ordinary generated ``name==version`` with SHA256 hashes and line
    continuations is supported. Includes, URL requirements, source archives,
    index options, environment markers and editable installs are not.
    """
    try:
        content = path.read_text()
    except OSError as exc:
        raise ConfigReferenceError(f"cannot read module dependency lock: {path}") from exc
    logical = re.sub(r"\\\r?\n", " ", content)
    requirements = []
    for line in logical.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if not _PIN.fullmatch(parts[0]) or len(parts) < 2 or any(not _HASH.fullmatch(part) for part in parts[1:]):
            raise ConfigSchemaError("module dependency locks require name==version and SHA256 hashes; includes, URLs and options are unsupported")
        name, version = parts[0].split("==", 1)
        requirements.append({"name": re.sub(r"[-_.]+", "-", name).lower(), "version": version, "line": " ".join(parts)})
    return requirements


def _audit_wheel(wheel, distribution_names, namespaces, commands, *, data_project=None):
    """Inspect a module OR dependency wheel before it can overwrite any files.

    The same function is embedded into the target-ABI installer. Keep it
    standard-library-only and independent of host module globals.
    """
    import hashlib
    from configparser import ConfigParser
    from email.parser import BytesParser
    from pathlib import PurePosixPath
    import re
    import zipfile

    own_namespaces, own_commands, own_resources = set(), set(), set()
    with zipfile.ZipFile(wheel) as archive:
        entries = [entry for entry in archive.namelist() if entry.endswith(".dist-info/METADATA")]
        if len(entries) != 1:
            raise ValueError("module/dependency wheel has an ambiguous distribution identity")
        identity = BytesParser().parsebytes(archive.read(entries[0]))
        name, version = identity.get("Name"), identity.get("Version")
        if not name or not version:
            raise ValueError("module/dependency wheel is missing its distribution identity")
        name = re.sub(r"[-_.]+", "-", name).lower()
        if name in distribution_names:
            raise ValueError("module/dependency distribution conflicts with the base environment or another wheel: " + name)
        for entry in archive.namelist():
            parts = PurePosixPath(entry).parts
            if not parts or PurePosixPath(entry).is_absolute() or ".." in parts or "\\" in entry:
                raise ValueError("module/dependency wheel has an unsafe file path")
            if entry.endswith(".pth"):
                raise ValueError("module/dependency wheels cannot install path hooks or external data/scripts")
            if parts[0].endswith(".data"):
                expected = ("data", "share", "ovlab", "extensions", data_project)
                data_directory = entries[0].split("/", 1)[0].removesuffix(".dist-info") + ".data"
                if (data_project is None or parts[0] != data_directory
                        or len(parts) < 7 or parts[1:6] != expected):
                    raise ValueError("module/dependency wheels cannot install path hooks or external data/scripts outside their own project assets")
                own_resources.add("/".join(parts[2:]))
                continue
            if not parts[0].endswith((".dist-info", ".egg-info")):
                own_namespaces.add(parts[0].split(".")[0])
            if entry.endswith(".dist-info/entry_points.txt"):
                parser = ConfigParser()
                parser.optionxform = str
                parser.read_string(archive.read(entry).decode())
                if parser.has_section("console_scripts"):
                    own_commands.update(parser["console_scripts"])
        overlap = own_namespaces & namespaces
        if overlap:
            raise ValueError("module/dependency import namespace conflicts with the base environment or another wheel: " + ", ".join(sorted(overlap)))
        if own_commands & commands:
            raise ValueError("module/dependency console command conflicts with the base environment or another wheel")
    distribution_names.add(name)
    namespaces.update(own_namespaces)
    commands.update(own_commands)
    return {"name": name, "version": version, "file": wheel.name,
            "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "namespaces": sorted(own_namespaces), "commands": sorted(own_commands),
            "project_resources": sorted(own_resources)}


def _check_project_asset_destination(prefix, project):
    """Reject preexisting or redirected asset destinations in a role image."""
    from pathlib import Path

    target = Path(prefix).resolve()
    for part in ("share", "ovlab", "extensions", project):
        target = target / part
        if target.is_symlink():
            raise ValueError("module project asset destination cannot contain symlinks: " + project)
    if target.exists():
        raise ValueError("module project assets conflict with the base environment: " + project)


# Executed inside the target base image, ensuring wheels use its Python ABI.
_INSTALL_SCRIPT = inspect.getsource(_audit_wheel) + inspect.getsource(_check_project_asset_destination) + r'''
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import PurePosixPath
from pip._vendor.packaging.version import Version

ROOT = Path('/opt/ovlab/module-artifact')
plan = json.loads(Path('/tmp/ovlab-module-build-plan.json').read_text())
canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
normalize = lambda name: re.sub(r'[-_.]+', '-', name).lower()
def installed():
    return {normalize(dist.metadata['Name']): dist.version for dist in metadata.distributions() if dist.metadata['Name']}
def run(*args):
    subprocess.run([sys.executable, '-m', 'pip', *args], check=True,
                   env={**os.environ, 'SOURCE_DATE_EPOCH': '315532800'})
def issues():
    checked = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    if checked.returncode not in (0, 1):
        raise SystemExit('cannot inspect module execution dependencies: ' + checked.stderr)
    return set(checked.stdout.splitlines()) if checked.returncode else set()
def namespace(path):
    parts = PurePosixPath(str(path)).parts
    if not parts or parts[0] in ('.', '..') or parts[0].endswith(('.dist-info', '.egg-info')):
        return None
    return parts[0].split('.')[0]
before = installed()
before_issues = issues()
base_namespaces = set(sys.stdlib_module_names)
base_commands = set()
for dist in metadata.distributions():
    base_namespaces.update(value for value in (namespace(path) for path in dist.files or ()) if value)
    base_commands.update(entry.name for entry in dist.entry_points if entry.group == 'console_scripts')
with tempfile.TemporaryDirectory(prefix='ovlab-module-wheels-') as temporary:
    temporary = Path(temporary)
    source = temporary / 'artifact'
    shutil.copytree(ROOT, source, symlinks=True)
    wheels = temporary / 'wheels'
    wheels.mkdir()
    wheel_inventory, module_wheels = [], []
    names = set(before)
    for project, package in sorted(plan['packages'].items()):
        destination = wheels / project
        destination.mkdir()
        run('wheel', '--no-deps', '--no-build-isolation', '--no-cache-dir', '--wheel-dir', str(destination), str(source / package['path']))
        built = sorted(destination.glob('*.whl'))
        if len(built) != 1:
            raise SystemExit('each selected module project must build exactly one wheel')
        wheel, = built
        try:
            record = _audit_wheel(wheel, names, base_namespaces, base_commands, data_project=project)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if record['project_resources']:
            try:
                _check_project_asset_destination(sys.prefix, project)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        wheel_inventory.append(record)
        module_wheels.append(wheel)
    dependency_inventory, base_pins, new_pins = [], [], []
    for pin in plan['dependencies']:
        if pin['name'] in before:
            if Version(pin['version']) != Version(before[pin['name']]):
                raise SystemExit('module dependency lock conflicts with the base environment: ' + pin['name'])
            base_pins.append({'name': pin['name'], 'version': before[pin['name']]})
        elif pin['name'] in names:
            raise SystemExit('module dependency lock conflicts with a selected module distribution: ' + pin['name'])
        else:
            new_pins.append(pin['line'])
    dependencies = temporary / 'dependencies'
    dependencies.mkdir()
    if new_pins:
        requirements = temporary / 'dependencies.txt'
        requirements.write_text('\n'.join(sorted(set(new_pins))) + '\n')
        run('download', '--no-cache-dir', '--no-deps', '--only-binary=:all:', '--require-hashes', '--dest', str(dependencies), '-r', str(requirements))
        for wheel in sorted(dependencies.glob('*.whl')):
            try:
                dependency_inventory.append(_audit_wheel(wheel, names, base_namespaces, base_commands))
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
    # Every new wheel has passed the same ownership checks before any install.
    run('install', '--no-cache-dir', '--no-deps', '--no-index',
        *map(str, module_wheels + sorted(dependencies.glob('*.whl'))))
    after = installed()
    changed = [name for name, version in before.items() if after.get(name) != version]
    if changed:
        raise SystemExit('module dependency locks conflict with the base environment: ' + ', '.join(sorted(changed)))
    new_issues = issues() - before_issues
    if new_issues:
        raise SystemExit('module dependencies are incompatible or missing: ' + '; '.join(sorted(new_issues)))
    output = Path('/usr/share/ovlab/module-image.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(canonical({**plan['identity'], 'wheels': wheel_inventory,
                                 'dependency_wheels': dependency_inventory, 'base_dependency_pins': base_pins,
                                 'environment': after,
                                 'preexisting_dependency_issues': sorted(before_issues)}) + b'\n')
    output.chmod(0o444)
'''


def _image_reference(value, label):
    if not isinstance(value, str) or not _REFERENCE.fullmatch(value):
        raise ConfigSchemaError(f"{label} must be a Docker image reference")
    return value


def _inspect(base_image, runner):
    from .execution_artifacts import from_environment
    artifacts = from_environment()
    if artifacts is not None:
        info=artifacts.inspect(base_image)
        _,row=artifacts.resolve(base_image)
        return info['id'],row['runtime_user'],None
    result = runner(["docker", "image", "inspect", "--format", "{{json .}}", base_image],
                    text=True, capture_output=True, check=False)
    if result.returncode:
        raise ConfigReferenceError(f"module base image is unavailable locally: {base_image}")
    try:
        row = json.loads(result.stdout)
        digest, user = row["Id"], row.get("Config", {}).get("User", "") or "0"
        if not _IMAGE_ID.fullmatch(digest) or not _USER.fullmatch(user):
            raise ValueError("invalid image identity or runtime user")
        repo_digests = row.get("RepoDigests", []) or []
        if not isinstance(repo_digests, list) or any(not isinstance(value, str) or not _REPO_DIGEST.fullmatch(value) for value in repo_digests):
            raise ValueError("invalid repository digest")
    except (ValueError, TypeError, KeyError) as exc:
        raise ConfigCompatibilityError("cannot determine immutable module base image identity and runtime user") from exc
    return digest, user, sorted(repo_digests)[0] if repo_digests else None


def _assert_base(reference, expected_id, runner):
    actual, _, _ = _inspect(reference, runner)
    if actual != expected_id:
        raise ConfigCompatibilityError("module base image changed while preparing or building its derived image")


@contextmanager
def _base_reference(base_id, repo_digest, runner):
    """Dockerfile FROM accepts repository references, not a bare config ID.

    Even locally recorded RepoDigests may trigger registry resolution with
    BuildKit. Give the captured local image ID a private temporary alias and
    verify it around the build. Never retag or remove the user's base reference.
    """
    alias = f"ovlab-module-base:{uuid.uuid4().hex}"
    tagged = runner(["docker", "image", "tag", base_id, alias], check=False, text=True, capture_output=True)
    if tagged.returncode:
        raise ConfigCompatibilityError("cannot create a private alias for the local module base image")
    try:
        _assert_base(alias, base_id, runner)
        yield alias
        _assert_base(alias, base_id, runner)
    finally:
        # If another actor changed the private alias, preserve their image and
        # fail rather than deleting a tag that no longer belongs to this build.
        _assert_base(alias, base_id, runner)
        removed = runner(["docker", "image", "rm", alias], check=False, text=True, capture_output=True)
        if removed.returncode:
            raise ConfigCompatibilityError(f"cannot remove temporary module base alias: {alias}")


def build_module_image(artifact_path, *, base_image, image, offline=False, dry_run=False, runner=subprocess.run):
    """Build a derived image for one purpose-specific selected module artifact.

    Resolving a tag to its local image ID is read-only and happens even for a
    dry run; no image is pulled and no artifact is acquired implicitly. Runtime
    dependencies must already exist in the base or be supplied as hashed pins.
    Base distributions cannot be replaced by a module's dependency lock.
    """
    artifact = verify_module_artifact(artifact_path)
    _image_reference(base_image, "base_image")
    _image_reference(image, "image")
    base_id, user, repo_digest = _inspect(base_image, runner)
    packages = artifact.manifest["packages"]
    requirements = []
    dependencies = []
    for project, package in sorted(packages.items()):
        for relative in package["requirements"]:
            path = _bounded(artifact.path, f"{package['path']}/{relative}")
            dependencies.extend(_requirements(path))
            requirements.append(path.relative_to(artifact.path).as_posix())
    recipe = ("ARG OVLAB_MODULE_BASE_IMAGE=scratch\nFROM ${OVLAB_MODULE_BASE_IMAGE}\nUSER 0\n"
              "COPY artifact /opt/ovlab/module-artifact\n"
              "COPY install-modules.py /tmp/ovlab-install-modules.py\n"
              "COPY build-plan.json /tmp/ovlab-module-build-plan.json\n"
              "RUN python /tmp/ovlab-install-modules.py && rm /tmp/ovlab-install-modules.py /tmp/ovlab-module-build-plan.json\n"
              "RUN find /opt/ovlab/module-artifact -type d -exec chmod a+rx {} +\n"
              "ENV OVLAB_MODULE_ARTIFACT_ROOT=/opt/ovlab/module-artifact\n"
              f"USER {user}\n")
    identity = {"schema_version": MODULE_BUILD_SCHEMA, "artifact_id": artifact.artifact_id,
                "artifact_sha256": artifact.sha256, "purpose": artifact.purpose,
                "base_image_id": base_id, "runtime_user": user,
                "dependency_plan_sha256": hashlib.sha256(_canonical(dependencies)).hexdigest(),
                "recipe_sha256": hashlib.sha256(recipe.encode()).hexdigest(),
                "installer_sha256": hashlib.sha256(_INSTALL_SCRIPT.encode()).hexdigest()}
    signature = hashlib.sha256(_canonical(identity)).hexdigest()
    identity["build_sha256"] = signature
    command = ["docker", "build", "--pull=false", "--network", "none" if offline else "default", "--tag", image,
               "--label", f"io.github.ovlab.module-build.sha256={signature}",
               "--label", f"io.github.ovlab.module-artifact.sha256={artifact.sha256}",
               "--label", f"io.github.ovlab.module-purpose={artifact.purpose}",
               "--label", f"io.github.ovlab.module-base.image={base_id}"]
    result = {**identity, "image": image, "base_image": base_image, "offline": bool(offline),
              "side_effects_performed": not dry_run,
              "base_repo_digest": repo_digest,
              "base_image_reference": "<private-temporary-local-image-alias>",
              "command": command + ["--build-arg", "OVLAB_MODULE_BASE_IMAGE=<private-temporary-local-image-alias>", "<isolated-module-context>"]}
    if dry_run:
        return result
    from .execution_artifacts import from_environment
    if from_environment() is not None:
        raise ConfigCompatibilityError("prepared execution cannot build a missing module image; prepare it on the build host")
    with tempfile.TemporaryDirectory(prefix="ovlab-module-build-") as temporary:
        context = Path(temporary)
        shutil.copytree(artifact.path, context / "artifact", symlinks=True)
        verify_module_artifact(context / "artifact", expected_sha256=artifact.sha256)
        (context / "Dockerfile").write_text(recipe)
        (context / "install-modules.py").write_text(_INSTALL_SCRIPT)
        (context / "build-plan.json").write_bytes(_canonical({"identity": identity, "packages": packages,
                                                            "requirements": sorted(set(requirements)), "dependencies": dependencies}))
        with _base_reference(base_id, repo_digest, runner) as reference:
            build_command = command + ["--build-arg", f"OVLAB_MODULE_BASE_IMAGE={reference}", str(context)]
            completed = runner(build_command, check=False, stdout=sys.stderr)
            if completed.returncode:
                raise ConfigCompatibilityError(f"module image build failed ({completed.returncode}); verify module/base dependency compatibility")
            verify_module_artifact(artifact.path, expected_sha256=artifact.sha256)
            result["base_image_reference"] = reference
            result["command"] = command + ["--build-arg", f"OVLAB_MODULE_BASE_IMAGE={reference}", "<isolated-module-context>"]
    return result

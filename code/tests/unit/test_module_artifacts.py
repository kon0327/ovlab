"""Module artifacts replay selected bytes independently of host registrations."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import pytest

from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_artifacts import artifact_catalog, freeze_module_artifact, verify_module_artifact
from ovlab_benchctl.module_build import _audit_wheel, _check_project_asset_destination, build_module_image


REF = "module:metric:toy/mean"
BASE = "sha256:" + "1" * 64


def project(root, *, requirements=None, kind="metric"):
    root.mkdir(parents=True)
    (root / "src/toy_module").mkdir(parents=True)
    (root / "src/toy_module/__init__.py").write_text("VALUE = 41\n")
    (root / "configs").mkdir()
    (root / "configs/default.yaml").write_text("kind: metric\nvalue: 41\n")
    (root / "pyproject.toml").write_text('[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="toy-module"\nversion="0.0.1"\n')
    descriptor = {"kind": kind, "api_version": "1", "entrypoint": "toy_module:VALUE"}
    if requirements is not None:
        (root / "locks").mkdir()
        (root / "locks/runtime.txt").write_text(requirements)
        descriptor["execution"] = {"requirements": "locks/runtime.txt"}
    (root / "extension.json").write_text(json.dumps({
        "schema_version": "ovlab.extension/v1", "id": "toy", "category": "module", "version": "0.0.1",
        "providers": {"mean": descriptor}, "configs": {"root": "configs"},
    }))
    return root


def catalog(root, source):
    return ExtensionCatalog(root, document={"schema_version": "ovlab.extensions/v1", "projects": {
        "toy": {"source": {"kind": "local", "path": str(source)}},
        "unrelated": {"source": {"kind": "git", "url": "https://unused.invalid/repo", "commit": "a" * 40}},
    }})


def artifact(tmp_path, **kwargs):
    source = project(tmp_path / "project", **kwargs)
    return freeze_module_artifact(catalog(tmp_path / "host", source), [REF], tmp_path / "store")


def test_local_freeze_is_declarative_and_has_no_unused_remote(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("local freeze started a process or tried network acquisition")
    monkeypatch.setattr(subprocess, "run", forbidden)
    item = artifact(tmp_path)
    assert item.purpose == "evaluation"
    assert set(item.manifest["lock"]["providers"]) == {REF}
    assert "unrelated" not in json.dumps(item.manifest)
    assert str(tmp_path) not in json.dumps(item.manifest)
    assert verify_module_artifact(item.path).sha256 == item.sha256


def test_artifact_sources_and_configs_survive_original_source_removal(tmp_path, monkeypatch):
    item = artifact(tmp_path)
    shutil.rmtree(tmp_path / "project")
    frozen = artifact_catalog(item)
    assert frozen.frozen
    provider = frozen.resolve_provider(REF)
    assert (provider.project_root / "src/toy_module/__init__.py").read_text() == "VALUE = 41\n"
    assert frozen.config_path("module://toy/default.yaml").read_text() == "kind: metric\nvalue: 41\n"
    with pytest.raises(ConfigReferenceError, match="frozen"):
        frozen.resolve_provider("module:metric:unrelated/missing")


def test_identity_is_location_independent_and_purpose_specific(tmp_path):
    source = project(tmp_path / "one")
    clone = tmp_path / "two"
    shutil.copytree(source, clone)
    first = freeze_module_artifact(catalog(tmp_path / "host1", source), [REF], tmp_path / "store1")
    relocated = freeze_module_artifact(catalog(tmp_path / "host2", clone), [REF], tmp_path / "store2")
    recompute = freeze_module_artifact(catalog(tmp_path / "host2", clone), [REF], tmp_path / "store2", purpose="recompute")
    config = freeze_module_artifact(catalog(tmp_path / "host2", clone), [REF], tmp_path / "store2", configs={REF: {"threshold": 3}})
    assert first.artifact_id == relocated.artifact_id
    assert len({first.artifact_id, recompute.artifact_id, config.artifact_id}) == 3


@pytest.mark.parametrize("change", ["missing", "changed", "extra", "symlink"])
def test_verification_rejects_incomplete_or_modified_artifact(tmp_path, change):
    item = artifact(tmp_path)
    path = item.path / "sources/toy/self/src/toy_module/__init__.py"
    path.chmod(0o644)
    if change == "missing":
        path.unlink()
    elif change == "changed":
        path.write_text("VALUE = 42\n")
    elif change == "extra":
        path.with_name("unexpected.py").write_text("hidden code\n")
    else:
        path.unlink()
        path.symlink_to(tmp_path / "project/src/toy_module/__init__.py")
    with pytest.raises((ConfigCompatibilityError, ConfigReferenceError), match="changed|incomplete|escapes"):
        verify_module_artifact(item.path)


def test_manifest_identity_and_expected_digest_are_checked(tmp_path):
    item = artifact(tmp_path)
    with pytest.raises(ConfigCompatibilityError, match="identity"):
        verify_module_artifact(item.path, expected_sha256="0" * 64)
    manifest = item.path / "artifact.json"
    manifest.chmod(0o644)
    document = json.loads(manifest.read_text())
    document["purpose"] = "recompute"
    manifest.write_text(json.dumps(document))
    with pytest.raises(ConfigCompatibilityError, match="identity"):
        verify_module_artifact(item.path)


def test_manifest_cannot_be_an_external_symlink(tmp_path):
    item = artifact(tmp_path)
    document = tmp_path / "outside.json"
    shutil.copyfile(item.path / "artifact.json", document)
    (item.path / "artifact.json").unlink()
    (item.path / "artifact.json").symlink_to(document)
    with pytest.raises(ConfigReferenceError, match="manifest.*symlink"):
        verify_module_artifact(item.path)


@pytest.mark.parametrize("change", ["packages", "configs", "purpose"])
def test_self_hashed_but_invalid_artifact_metadata_is_rejected(tmp_path, change):
    item = artifact(tmp_path)
    path = item.path / "artifact.json"
    document = json.loads(path.read_text())
    if change == "packages":
        document["packages"]["unselected"] = document["packages"]["toy"]
    elif change == "configs":
        document["configs"]["module:metric:unselected/metric"] = {}
    else:
        document["purpose"] = "report"
    payload = {key: value for key, value in document.items() if key != "artifact_id"}
    document["artifact_id"] = "module-" + hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path.chmod(0o644)
    path.write_text(json.dumps(document))
    with pytest.raises(ConfigSchemaError, match="selection|purpose"):
        verify_module_artifact(item.path)


def test_freeze_preserves_exact_executable_mask(tmp_path):
    source = project(tmp_path / "project")
    executable = source / "script.py"
    executable.write_text("print('hello')\n")
    executable.chmod(0o700)
    item = freeze_module_artifact(catalog(tmp_path / "host", source), [REF], tmp_path / "store")
    assert (item.path / "sources/toy/self/script.py").stat().st_mode & 0o111 == 0o100
    assert verify_module_artifact(item.path)


def test_source_edit_after_freeze_cannot_change_existing_artifact(tmp_path):
    item = artifact(tmp_path)
    (tmp_path / "project/src/toy_module/__init__.py").write_text("VALUE = 42\n")
    another = freeze_module_artifact(catalog(tmp_path / "host", tmp_path / "project"), [REF], tmp_path / "store")
    assert another.artifact_id != item.artifact_id
    assert verify_module_artifact(item.path).artifact_id == item.artifact_id


def test_existing_artifact_is_verified_before_deduplication(tmp_path):
    item = artifact(tmp_path)
    path = item.path / "sources/toy/self/src/toy_module/__init__.py"
    path.chmod(0o644)
    path.write_text("VALUE = 42\n")
    with pytest.raises(ConfigCompatibilityError, match="contents"):
        freeze_module_artifact(catalog(tmp_path / "host", tmp_path / "project"), [REF], tmp_path / "store")


@pytest.mark.parametrize("options", [
    {"purpose": "unknown"}, {"purpose": "report"}, {"configs": {"other": {}}}, {"configs": {REF: float("nan")}},
])
def test_freeze_rejects_wrong_purpose_or_outside_configuration(tmp_path, options):
    source = project(tmp_path / "project")
    with pytest.raises(ConfigSchemaError):
        freeze_module_artifact(catalog(tmp_path / "host", source), [REF], tmp_path / "store", **options)


def test_module_report_artifact_uses_same_engine(tmp_path):
    source = project(tmp_path / "project", kind="report")
    item = freeze_module_artifact(catalog(tmp_path / "host", source), ["module:report:toy/mean"], tmp_path / "store", purpose="report")
    assert item.purpose == "report"
    assert artifact_catalog(item).resolve_provider("module:report:toy/mean").ref.kind == "report"


def test_freeze_rejects_symlink_store(tmp_path):
    source = project(tmp_path / "project")
    (tmp_path / "actual").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path / "actual", target_is_directory=True)
    with pytest.raises(ConfigReferenceError, match="symlink"):
        freeze_module_artifact(catalog(tmp_path / "host", source), [REF], tmp_path / "linked/store")


@pytest.mark.parametrize("execution", [{"requirements": "../secret"}, {"requirements": "missing.txt"}, {"extra": "option"}])
def test_bounded_execution_metadata_rejects_unknown_or_missing_locks(tmp_path, execution):
    source = project(tmp_path / "project")
    path = source / "extension.json"
    document = json.loads(path.read_text())
    document["providers"]["mean"]["execution"] = execution
    path.write_text(json.dumps(document))
    with pytest.raises((ConfigReferenceError, ConfigSchemaError)):
        freeze_module_artifact(catalog(tmp_path / "host", source), [REF], tmp_path / "store")


def image_runner(calls, *, fail=False, user="10001:10001", repo_digests=(f"base@{BASE}",)):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"Id": BASE, "Config": {"User": user}, "RepoDigests": list(repo_digests)}))
        if command[:3] in (["docker", "image", "tag"], ["docker", "image", "rm"]):
            return SimpleNamespace(returncode=0)
        context = Path(command[-1])
        assert verify_module_artifact(context / "artifact")
        recipe = (context / "Dockerfile").read_text()
        assert "ARG OVLAB_MODULE_BASE_IMAGE=scratch\nFROM ${OVLAB_MODULE_BASE_IMAGE}\nUSER 0\n" in recipe
        assert recipe.endswith(f"USER {user or '0'}\n")
        assert "ENTRYPOINT" not in recipe and "CMD" not in recipe
        assert "--no-build-isolation" in (context / "install-modules.py").read_text()
        return SimpleNamespace(returncode=int(fail))
    return run


def test_composed_build_is_target_abi_pinned_and_preserves_base_runtime_user(tmp_path):
    item = artifact(tmp_path)
    calls = []
    result = build_module_image(item.path, base_image="base:local", image="test:local", offline=True, runner=image_runner(calls))
    assert result["base_image_id"] == BASE and result["side_effects_performed"]
    assert result["artifact_sha256"] == item.sha256
    command = next(command for command, _ in calls if command[:2] == ["docker", "build"])
    assert command[command.index("--network") + 1] == "none"
    assert "--pull=false" in command
    assert not Path(command[-1]).exists()


def test_dry_run_only_inspects_local_base_and_keeps_store_unchanged(tmp_path):
    item = artifact(tmp_path)
    calls = []
    result = build_module_image(item.path, base_image="base:local", image="test:local", dry_run=True, runner=image_runner(calls))
    assert len(calls) == 1 and not result["side_effects_performed"]


@pytest.mark.parametrize("lock", ["numpy>=1\n", "-r ../../secret\n", "https://example.com/source.whl\n", "name==1\n", "--index-url https://example.com\n", "name==1 --hash=sha256:nope\n"])
def test_module_build_rejects_unpinned_or_indirect_requirements(tmp_path, lock):
    item = artifact(tmp_path, requirements=lock)
    calls = []
    with pytest.raises(ConfigSchemaError, match="dependency locks"):
        build_module_image(item.path, base_image="base:local", image="test:local", runner=image_runner(calls))
    assert len(calls) == 1


def test_hashed_requirements_and_continuations_are_supported(tmp_path):
    lock = "# dependency lock\nnumpy==1.26.4 \\\n    --hash=sha256:" + "a" * 64 + "\n"
    item = artifact(tmp_path, requirements=lock)
    result = build_module_image(item.path, base_image="base:local", image="test:local", dry_run=True, runner=image_runner([]))
    assert result["build_sha256"]


def test_failed_composed_build_does_not_claim_success(tmp_path):
    item = artifact(tmp_path)
    with pytest.raises(ConfigCompatibilityError, match="build failed"):
        build_module_image(item.path, base_image="base:local", image="test:local", runner=image_runner([], fail=True))


def test_repo_digest_is_provenance_only_and_private_local_tag_prevents_registry_resolution(tmp_path):
    item = artifact(tmp_path)
    calls = []
    result = build_module_image(item.path, base_image="base:local", image="test:local", offline=True, runner=image_runner(calls))
    assert result["base_repo_digest"] == f"base@{BASE}"
    assert result["base_image_reference"].startswith("ovlab-module-base:")
    command = next(command for command, _ in calls if command[:2] == ["docker", "build"])
    assert f"OVLAB_MODULE_BASE_IMAGE={result['base_image_reference']}" in command
    assert any(command[:3] == ["docker", "image", "tag"] for command, _ in calls)


def test_module_build_reserves_stdout_for_cli_json(tmp_path):
    item = artifact(tmp_path)
    calls = []
    build_module_image(item.path, base_image="base:local", image="test:local", runner=image_runner(calls))
    for command, kwargs in calls:
        if command[:2] == ["docker", "build"]:
            assert kwargs["stdout"] is sys.stderr
        if command[:3] in (["docker", "image", "tag"], ["docker", "image", "rm"]):
            assert kwargs["capture_output"] and kwargs["text"]


@pytest.mark.parametrize("fail", [False, True])
def test_local_classic_image_gets_private_alias_and_cleanup_even_on_build_failure(tmp_path, fail):
    item = artifact(tmp_path)
    calls = []
    runner = image_runner(calls, fail=fail, repo_digests=())
    if fail:
        with pytest.raises(ConfigCompatibilityError, match="build failed"):
            build_module_image(item.path, base_image="base:local", image="test:local", runner=runner)
    else:
        build_module_image(item.path, base_image="base:local", image="test:local", runner=runner)
    tagged = next(command for command, _ in calls if command[:3] == ["docker", "image", "tag"])
    alias = tagged[-1]
    assert tagged[-2] == BASE and alias.startswith("ovlab-module-base:")
    assert calls[-1][0] == ["docker", "image", "rm", alias]
    assert sum(command[-1] == alias for command, _ in calls if command[:3] == ["docker", "image", "inspect"]) >= 2


def test_changed_private_alias_is_never_removed(tmp_path):
    item = artifact(tmp_path)
    calls = []
    original = image_runner(calls, repo_digests=())
    def runner(command, **kwargs):
        if command[:3] == ["docker", "image", "inspect"] and command[-1].startswith("ovlab-module-base:"):
            return SimpleNamespace(returncode=0, stdout=json.dumps({"Id": "sha256:" + "2" * 64, "Config": {"User": "0"}}))
        return original(command, **kwargs)
    with pytest.raises(ConfigCompatibilityError, match="base image changed"):
        build_module_image(item.path, base_image="base:local", image="test:local", runner=runner)
    assert not any(command[:3] == ["docker", "image", "rm"] for command, _ in calls)


def test_image_recipe_rejects_dockerfile_injection(tmp_path):
    item = artifact(tmp_path)
    with pytest.raises(ConfigSchemaError, match="image reference"):
        build_module_image(item.path, base_image="base\nRUN evil", image="test", runner=image_runner([]))
    with pytest.raises(ConfigCompatibilityError, match="runtime user"):
        build_module_image(item.path, base_image="base", image="test", runner=image_runner([], user="0\nRUN evil"))


def wheel(tmp_path, name, namespace, *, command=None, extra_file=None):
    filename = name.replace("-", "_") + "-1.0-py3-none-any.whl"
    path = tmp_path / filename
    metadata = name.replace("-", "_") + "-1.0.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(metadata + "/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        archive.writestr(namespace + "/__init__.py", "VALUE = 'new wheel'\n")
        if command:
            archive.writestr(metadata + "/entry_points.txt", f"[console_scripts]\n{command} = {namespace}:main\n")
        if extra_file:
            archive.writestr(extra_file, "new data\n")
    return path


def test_hashed_dependency_wheel_cannot_overwrite_base_namespace_under_another_distribution_name(tmp_path):
    dependency = wheel(tmp_path, "opencv-python-headless", "cv2")
    distributions, namespaces, commands = {"opencv-python"}, {"cv2"}, set()
    with pytest.raises(ValueError, match="namespace conflicts.*cv2"):
        _audit_wheel(dependency, distributions, namespaces, commands)
    assert distributions == {"opencv-python"} and namespaces == {"cv2"}


def test_dependency_wheel_cannot_overwrite_selected_module_namespace(tmp_path):
    module = wheel(tmp_path, "my-metric", "metric_implementation")
    dependency = wheel(tmp_path, "different-name", "metric_implementation")
    distributions, namespaces, commands = set(), set(), set()
    _audit_wheel(module, distributions, namespaces, commands)
    with pytest.raises(ValueError, match="namespace conflicts"):
        _audit_wheel(dependency, distributions, namespaces, commands)


def test_dependency_wheel_cannot_replace_a_base_console_command(tmp_path):
    dependency = wheel(tmp_path, "some-library", "some_library", command="ovlab")
    with pytest.raises(ValueError, match="console command conflicts"):
        _audit_wheel(dependency, {"ovlab-benchctl"}, {"ovlab_benchctl"}, {"ovlab"})


def test_unique_dependency_wheel_is_audited_and_recorded(tmp_path):
    dependency = wheel(tmp_path, "safe-library", "safe_library", command="safe-tool")
    distributions, namespaces, commands = {"ovlab-core"}, {"ovlab_core"}, {"ovlab"}
    record = _audit_wheel(dependency, distributions, namespaces, commands)
    assert record["name"] == "safe-library" and record["version"] == "1.0"
    assert record["sha256"] == hashlib.sha256(dependency.read_bytes()).hexdigest()
    assert "safe-library" in distributions and "safe_library" in namespaces and "safe-tool" in commands


@pytest.mark.parametrize("extra_file", ["escape.pth", "some-1.0.data/scripts/ovlab", "../ovlab_core/__init__.py"])
def test_dependency_wheel_cannot_install_path_hooks_external_scripts_or_escape(tmp_path, extra_file):
    dependency = wheel(tmp_path, "some-library", "some_library", extra_file=extra_file)
    with pytest.raises(ValueError, match="path hooks|unsafe file path"):
        _audit_wheel(dependency, set(), set(), set())


def test_selected_module_wheel_may_ship_only_its_own_project_resources(tmp_path):
    resource = 'my_metric-1.0.data/data/share/ovlab/extensions/my-metric/configs/default.yaml'
    module = wheel(tmp_path, 'my-metric', 'my_metric', extra_file=resource)
    namespaces = set()
    record = _audit_wheel(module, set(), namespaces, set(), data_project='my-metric')
    assert record['project_resources'] == ['share/ovlab/extensions/my-metric/configs/default.yaml']
    assert namespaces == {'my_metric'}
    with pytest.raises(ValueError, match='external data/scripts'):
        _audit_wheel(module, set(), set(), set())  # dependency wheels have no asset ownership


@pytest.mark.parametrize('resource', [
    'my_metric-1.0.data/data/share/ovlab/extensions/other/extension.json',
    'my_metric-1.0.data/data/share/ovlab/plugins/my-metric/extension.json',
    'my_metric-1.0.data/data/share/ovlab/extensions/my-metric/../../core/config.json',
    'other-1.0.data/data/share/ovlab/extensions/my-metric/extension.json',
    'my_metric-1.0.data/scripts/ovlab',
    'my_metric-1.0.data/purelib/ovlab_core/__init__.py',
    'my_metric-1.0.data/data/share/ovlab/extensions/my-metric/escape.pth',
])
def test_module_resource_permission_cannot_escape_selected_project(tmp_path, resource):
    module = wheel(tmp_path, 'my-metric', 'my_metric', extra_file=resource)
    with pytest.raises(ValueError, match='path hooks|unsafe file path'):
        _audit_wheel(module, set(), set(), set(), data_project='my-metric')


def test_module_assets_preserve_existing_base_project(tmp_path):
    target = tmp_path / 'share/ovlab/extensions/toy'
    target.mkdir(parents=True)
    sentinel = target / 'extension.json'
    sentinel.write_text('preserve')
    with pytest.raises(ValueError, match='conflict'):
        _check_project_asset_destination(tmp_path, 'toy')
    assert sentinel.read_text() == 'preserve'


@pytest.mark.parametrize('relative', ['share', 'share/ovlab', 'share/ovlab/extensions', 'share/ovlab/extensions/toy'])
def test_module_assets_cannot_follow_base_symlink(tmp_path, relative):
    outside = tmp_path / 'outside'
    outside.mkdir()
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        _check_project_asset_destination(tmp_path, 'toy')
    assert not list(outside.iterdir())


def test_module_asset_destination_check_has_no_side_effects(tmp_path):
    _check_project_asset_destination(tmp_path, 'toy')
    assert not list(tmp_path.iterdir())

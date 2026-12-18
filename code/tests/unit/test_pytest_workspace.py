"""Private test trees, immutable runtime pins and actual Python import provenance."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from helpers import quic_source_guard

ROOT = Path(__file__).resolve().parents[3]
BOOTSTRAP = runpy.run_path(str(ROOT / "deploy/scripts/test-workspace.py"))
PATHS = runpy.run_path(str(ROOT / "deploy/scripts/test-extension-paths.py"))


@pytest.mark.parametrize("with_git", [True, False])
def test_checkout_excludes_personal_inputs_and_uses_current_code(tmp_path, monkeypatch, with_git):
    source, target = tmp_path / "source", tmp_path / "copy"
    personal = ("runs/private", "configs/local/profile.yaml", "configs/.tests/private",
                "configs/extensions/registry.json", "experiments/recipe.yaml",
                "deploy/compose/.env", "plugins/.cache/extensions/private", "external/dev/private")
    for relative in (*personal, "configs/README.md", "deploy/compose/.env.example", "code/test.py"):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
    (source / "code/linked.py").symlink_to(source / personal[0])
    if with_git:
        subprocess.run(["git", "init", "-q", source], check=True)
        subprocess.run(["git", "-C", source, "add", "code/test.py"], check=True)
    (source / "code/test.py").write_text("current")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "foreign"))
    monkeypatch.setenv("OVLAB_DATA_ROOT", str(source / "runs"))
    monkeypatch.setenv("PYTHONPATH", str(source / "external/dev"))
    env = BOOTSTRAP["test_environment"](tmp_path)
    assert not {"OVLAB_DATA_ROOT", "PYTHONPATH", "GIT_DIR"} & env.keys()
    BOOTSTRAP["copy_checkout"](source, target, env)
    assert (target / "code/test.py").read_text() == "current"
    assert (target / "deploy/compose/.env.example").is_file()
    assert not (target / "code/linked.py").exists()
    assert all(not (target / relative).exists() for relative in personal)


def test_cli_refuses_existing_fixture_directory(tmp_path):
    fixture = runpy.run_path(str(ROOT / "code/tests/unit/cli/conftest.py"))["cli_configurations"]
    sentinel = tmp_path / "configs/.tests/user-file"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("preserve")
    with pytest.raises(RuntimeError, match="already exists"):
        with fixture(tmp_path):
            pytest.fail("fixture must not overwrite an existing directory")
    assert sentinel.read_text() == "preserve"


def test_quic_exports_both_manifest_revisions_without_using_modified_files(tmp_path):
    sources = {}
    packages = {"openvla-quic": "quic_petf", "quic-peft-vla": "src/quic_petf_vla"}
    for name, package in packages.items():
        repo = tmp_path / "external" / name
        path = repo / package / "__init__.py"
        path.parent.mkdir(parents=True)
        path.write_text("pinned")
        git = ["git", "-C", repo, "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "remote", "add", "origin", repo.as_uri()], check=True)
        subprocess.run([*git, "add", package], check=True)
        subprocess.run([*git, "commit", "-qm", "pinned"], check=True)
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        sources[name] = {"kind": "git", "url": repo.as_uri(), "commit": commit}
        path.write_text("development")
        subprocess.run([*git, "commit", "-qam", "different HEAD"], check=True)
    catalog = SimpleNamespace(root=tmp_path, project_manifest=lambda project: {"sources": sources})
    workspace = tmp_path / "isolated"
    paths = PATHS["stage_quic"](tmp_path, workspace, catalog)
    for path, (name, package) in zip(paths, packages.items(), strict=True):
        assert (path / Path(package).name / "__init__.py").read_text() == "pinned"
        assert (tmp_path / "external" / name / package / "__init__.py").read_text() == "development"
    sources["openvla-quic"]["url"] = "https://example.invalid/another.git"
    with pytest.raises(ValueError, match="matching local Git source"):
        PATHS["stage_quic"](tmp_path, tmp_path / "second", catalog)


def test_import_check_rejects_an_installed_or_already_imported_collision(tmp_path, monkeypatch):
    name = "quic_petf_vla"
    expected = tmp_path / "pinned" / name
    installed = tmp_path / "site-packages" / name
    for package in (installed, expected):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("raise RuntimeError('must not execute at preflight')")
    monkeypatch.setattr(quic_source_guard, "PACKAGES", {name: expected})
    for module in list(sys.modules):
        if module.partition(".")[0] == name:
            monkeypatch.delitem(sys.modules, module)
    monkeypatch.syspath_prepend(str(installed.parent))
    with pytest.raises(pytest.UsageError, match="unexpected quic_petf_vla import"):
        quic_source_guard.check_imports()
    monkeypatch.syspath_prepend(str(expected.parent))
    quic_source_guard.check_imports()
    (installed / "adapter.py").write_text("raise RuntimeError('must never be imported')")
    with pytest.raises(pytest.UsageError, match="unexpected quic_petf_vla.adapter import"):
        quic_source_guard.QuicImports.find_spec(name + ".adapter", [str(installed)])
    monkeypatch.setitem(sys.modules, name + ".adapter", SimpleNamespace(__file__=installed / "adapter.py"))
    with pytest.raises(pytest.UsageError, match="unexpected quic_petf_vla.adapter module"):
        quic_source_guard.check_imports()


def test_private_registry_uses_external_checkout_and_disposable_module(tmp_path):
    source, workspace = tmp_path / "source", tmp_path / "checkout"
    plugin = tmp_path / "separate" / "provider"
    plugin.mkdir(parents=True)
    (source / "external").mkdir(parents=True)
    (source / "external/provider").symlink_to(plugin, target_is_directory=True)
    for tree in (source, workspace):
        (tree / "configs").mkdir(parents=True)
        (tree / "modules/test").mkdir(parents=True)
        (tree / "modules/test/extension.json").write_text("{}")
    registry = source / "configs/local.json"
    original = json.dumps({
        "schema_version": "ovlab.extensions/v1",
        "projects": {
            "provider": {"source": {"kind": "local", "path": "external/provider"},
                         "manifest": "extension.local.json"},
            "test": {"source": {"kind": "local", "path": "modules/test"}},
        },
        "infrastructure": {"sources": {}, "builds": {}},
    })
    registry.write_text(original)
    target = PATHS["stage_registry"](workspace, source, registry)
    projects = json.loads(target.read_text())["projects"]
    assert projects["provider"]["source"]["path"] == str(plugin)
    assert projects["provider"]["manifest"] == "extension.local.json"
    assert projects["test"]["source"]["path"] == str(workspace / "modules/test")
    assert registry.read_text() == original
    assert not (workspace / "external").exists()

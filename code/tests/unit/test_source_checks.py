"""Git validation costs scale with distinct source pins in one read-only operation."""
from concurrent.futures import ThreadPoolExecutor
import subprocess

import pytest

from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.source_checks import PinnedCheckout, extension_cache, planning_sources, preview_sources


def git(path, *args):
    return subprocess.check_output(
        ["git", "-C", str(path), "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "commit.gpgsign=false", *args], text=True,
    ).strip()


@pytest.fixture
def checkout(tmp_path):
    project = tmp_path / "source"
    project.mkdir()
    git(project, "init", "-q")
    git(project, "remote", "add", "origin", project.as_uri())
    (project / "extension.json").write_text("{}")
    (project / ".gitignore").write_text("*.local\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "fixture")
    source = {"kind": "git", "url": project.as_uri(), "commit": git(project, "rev-parse", "HEAD")}
    document = {"schema_version": "ovlab.extensions/v1", "projects": {"sample": {"source": source}}}
    catalog = ExtensionCatalog(tmp_path, document=document)
    path = extension_cache(catalog.root, source) / "external/project"
    path.parent.mkdir(parents=True)
    project.rename(path)
    return catalog, path


def test_nested_readers_share_only_the_current_plan(checkout, monkeypatch):
    catalog, path = checkout
    checks = []
    check = PinnedCheckout._check

    def counted(self):
        checks.append(self.path)
        check(self)

    monkeypatch.setattr(PinnedCheckout, "_check", counted)
    for _ in range(2):
        checks.clear()
        with planning_sources():
            for _ in range(10):
                with planning_sources():
                    assert catalog.project_root("sample") == path
                    other = ExtensionCatalog(catalog.root, document=catalog.document)
                    assert other.project_root("sample") == path
            assert checks == [path]
        assert checks == [path, path]
    checks.clear()
    with pytest.raises(RuntimeError, match="abort"), planning_sources():
        catalog.project_root("sample")
        raise RuntimeError("abort")
    catalog.project_root("sample")
    assert checks == [path, path]


@pytest.mark.parametrize("change", ["origin", "head", "manifest", "untracked", "ignored", "symlink", "missing"])
def test_drift_between_first_read_and_plan_return_is_fatal(checkout, change):
    catalog, path = checkout
    with pytest.raises((ConfigReferenceError, ConfigCompatibilityError)), planning_sources():
        catalog.project_root("sample")
        if change == "origin":
            git(path, "remote", "set-url", "origin", path.as_uri())
        elif change == "head":
            git(path, "commit", "-qm", "second", "--allow-empty")
        elif change == "manifest":
            (path / "extension.json").write_text('{"other":true}')
        elif change in ("untracked", "ignored"):
            (path / ("new.local" if change == "ignored" else "new.py")).write_text("example")
        else:
            moved = path.rename(path.with_name("moved"))
            if change == "symlink":
                path.symlink_to(moved, target_is_directory=True)


def test_preview_does_not_authorize_execution_or_mutating_access(checkout):
    catalog, path = checkout

    @preview_sources
    def resolve(*, dry_run):
        return catalog.project_root("sample")

    assert resolve(dry_run=True) == path
    (path / "extra").write_text("modified")
    with pytest.raises(ConfigCompatibilityError, match="pinned commit"):
        resolve(dry_run=False)
    (path / "extra").unlink()
    with planning_sources():
        catalog.project_root("sample")
        (path / "extra").write_text("modified")
        with pytest.raises(ConfigCompatibilityError, match="pinned commit"):
            resolve(dry_run=False)
        with pytest.raises(ConfigCompatibilityError, match="pinned commit"):
            catalog.project_root("sample", acquire=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(ConfigCompatibilityError, match="pinned commit"):
                pool.submit(catalog.project_root, "sample").result()
        (path / "extra").unlink()

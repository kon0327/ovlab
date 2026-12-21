"""Distribution boundaries for the public and explicitly private catalogs."""
import json
from pathlib import Path
import runpy
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _catalog(path):
    script = path.read_text(encoding="utf-8")
    return json.loads(script.split("window.OVLAB_BUILDER_CATALOG = ", 1)[1].removesuffix(";\n"))


def test_local_recipes_and_registry_overrides_cannot_change_public_bytes(studio_checkout, monkeypatch):
    root, generator = studio_checkout
    public = root / generator.EDITOR / "catalog.js"
    generator.main([], root=root)
    expected = public.read_bytes()
    example = root / "examples/experiments" / generator.EXAMPLES[0]
    private = example.read_text().replace("Public", "Private marker")
    (root / "experiments/workflows/personal.yaml").write_text(private)
    (root / "examples/experiments/unlisted.yaml").write_text(private)
    (root / "config/policies/unlisted.yaml").write_text(private)
    (root / "configs/extensions").mkdir(parents=True)
    registry = root / "configs/extensions/registry.json"
    registry.write_text("invalid private registry " + str(root))
    monkeypatch.setenv("OVLAB_EXTENSION_REGISTRY", str(registry))
    generator.main(["--check"], root=root)
    generator.main([], root=root)
    assert public.read_bytes() == expected
    assert b"Private marker" not in expected and str(root).encode() not in expected
    assert not _catalog(public)["private"] and "generated_at" not in _catalog(public)
    other = root.with_name("another-path")
    shutil.copytree(root, other)
    generator.main(["--check"], root=other)
    example.write_text(example.read_text().replace("Public", "Edited example"))
    with pytest.raises(SystemExit):
        generator.main(["--check"], root=root)
    assert public.read_bytes() == expected


def test_private_export_is_a_separate_standalone_bundle(studio_checkout):
    root, generator = studio_checkout
    generator.main([], root=root)
    source = root / generator.EDITOR
    public = (source / "catalog.js").read_bytes()
    recipe = root / "experiments/workflows/personal.yaml"
    example = root / "examples/experiments" / generator.EXAMPLES[0]
    recipe.write_text(example.read_text().replace("Public", "Private marker"))
    (recipe.parent / "private.json").write_text(json.dumps({
        "kind": "workflow", "schema_version": "ovlab.experiment/v1",
        "id": "json-configuration", "name": "</script> private JSON",
        "reporting": {"config": "module://reports-standard/report/workflow.yaml"},
    }))
    (recipe.parent / "broken.yaml").write_text("kind: workflow\nid: missing-fields\n")
    generator.main(["--private"], root=root)
    target = source / ".generated"
    assert {item.name for item in target.iterdir()} == {*generator.ASSETS, "catalog.js"}
    assert all((target / name).read_bytes() == (source / name).read_bytes() for name in generator.ASSETS)
    private = _catalog(target / "catalog.js")
    assert private["private"]
    assert any(item["document"]["name"] == "Private marker" for item in private["workflows"])
    assert any(item["document"]["name"] == "</script> private JSON" for item in private["workflows"])
    assert b"</script>" not in (target / "catalog.js").read_bytes()
    assert [item["ref"] for item in private["excluded"]] == ["experiments/workflows/broken.yaml"]
    assert str(root).encode() not in (target / "catalog.js").read_bytes()
    for existing in (source, target, source / 'unignored'):
        with pytest.raises(SystemExit):
            generator.main(["--private", str(existing)], root=root)
    assert (source / "catalog.js").read_bytes() == public


@pytest.mark.parametrize("path", ["/home/person/local.yaml", "C:\\Users\\person\\local.yaml",
                                  "file:///local", "error reading /home/person/local.yaml"])
def test_nonportable_catalog_does_not_replace_public_copy(studio_checkout, path):
    root, generator = studio_checkout
    generator.main([], root=root)
    public = root / generator.EDITOR / "catalog.js"
    before = public.read_bytes()
    example = root / "examples/experiments" / generator.EXAMPLES[0]
    example.write_text(example.read_text().replace("Public", json.dumps(path)))
    with pytest.raises(ValueError, match="cannot validate public catalog input") as error:
        generator.main([], root=root)
    assert "local path" in str(error.value.__cause__)
    assert public.read_bytes() == before


def test_pages_build_only_includes_public_editor_and_versioned_links(tmp_path):
    from ovlab_benchctl.workflow_catalog import ASSETS

    build = runpy.run_path(str(ROOT / "deploy/scripts/build-pages.py"))["build"]
    site, revision = tmp_path / "site", "1" * 40
    build(ROOT, site, revision)
    assert {p.name for p in (site / "studio").iterdir()} == {*ASSETS, "catalog.js"}
    assert {p.name for p in site.iterdir()} == {
        "index.html", "mark.svg", "ovlab.svg", "site.css", "site.js",
        "studio.png", "playground.png", "studio", ".nojekyll",
    }
    assert not _catalog(site / "studio/catalog.js")["private"]
    assert "connect-src 'none'" in (site / "studio/index.html").read_text()
    home = (site / "index.html").read_text()
    assert f"/blob/{revision}/CONTRIBUTING.md" in home
    assert (ROOT / "VERSION").read_text().strip() in home
    assert f"git switch --detach {revision}" in home
    with pytest.raises(FileExistsError):
        build(ROOT, site, revision)


def test_pages_build_rejects_private_catalog_without_leaving_partial_output(tmp_path):
    script = runpy.run_path(str(ROOT / "deploy/scripts/build-pages.py"))
    checkout = tmp_path / "checkout"
    for path in (script["SITE"], script["EDITOR"]):
        shutil.copytree(ROOT / path, checkout / path)
    shutil.copyfile(ROOT / "VERSION", checkout / "VERSION")
    (checkout / script["SITE"] / "index.html").write_text("<html></html>")
    (checkout / script["EDITOR"] / "catalog.js").write_text('window.OVLAB_BUILDER_CATALOG = {"private":true};\n')
    with pytest.raises(ValueError, match="public Studio catalog"):
        script["build"](checkout, tmp_path / "site", "1" * 40)
    assert not (tmp_path / "site").exists()

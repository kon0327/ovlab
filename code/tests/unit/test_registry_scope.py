"""Registry selection is independent of provider kind and scoped to one operation."""
import json

import pytest

from ovlab_benchctl import registry
from ovlab_benchctl.errors import ConfigSchemaError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.policy_plugins import registry_document


def put(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "ovlab.extensions/v1", "projects": {}, **fields}))
    return path


def test_catalog_and_worker_view_share_nested_overrides(tmp_path, monkeypatch):
    public = put(tmp_path / "plugins/registry.json")
    override = put(tmp_path / "extra.json", infrastructure={"sources": {"extra": {"kind": "local", "path": "."}}})
    monkeypatch.setenv("OVLAB_EXTENSION_REGISTRY", override.name)
    assert ExtensionCatalog(tmp_path).path == override
    with registry.registry_scope(tmp_path, {}):
        assert ExtensionCatalog(tmp_path).path == public
        assert registry_document()["sources"] == {}
        local = put(tmp_path / "configs/extensions/registry.json")
        assert ExtensionCatalog(tmp_path).path == local
        with registry.registry_scope(tmp_path, {"OVLAB_EXTENSION_REGISTRY": override.name}):
            assert registry.registry_path() == override
            assert "@infrastructure/extra" in registry_document()["sources"]
            assert ExtensionCatalog(tmp_path, registry_path=public).path == public
        assert registry.registry_path() == local
    assert ExtensionCatalog(tmp_path).path == override


def test_frozen_selection_never_falls_back_to_the_host(tmp_path, monkeypatch):
    local = put(tmp_path / "configs/extensions/registry.json")
    (tmp_path / "configs/.ovlab-bundle.json").write_text("{}")
    monkeypatch.setenv("OVLAB_EXTENSION_REGISTRY", "missing.json")
    assert ExtensionCatalog(tmp_path).path == local
    with pytest.raises(ConfigSchemaError, match="runtime.json"):
        registry_document(tmp_path)


@pytest.mark.parametrize("version", ["ovlab.plugins/v1", "ovlab.plugins/v2", registry.RUNTIME_SCHEMA])
def test_registration_rejects_resolved_and_obsolete_documents(tmp_path, version):
    put(tmp_path / "plugins/registry.json", schema_version=version, sources={}, builds={}, plugins={})
    with registry.registry_scope(tmp_path, {}), pytest.raises(ConfigSchemaError, match="ovlab.extensions/v1"):
        registry_document()


def test_only_installed_worker_can_supply_a_resolved_image_catalog(tmp_path, monkeypatch):
    installed = put(tmp_path / "image.json", schema_version=registry.RUNTIME_SCHEMA,
                    sources={}, builds={}, plugins={}, source_identities={})
    monkeypatch.setattr(registry, "INSTALLED_REGISTRY", installed)
    with registry.registry_scope(tmp_path, {}):
        assert ExtensionCatalog(tmp_path).document == {"schema_version": "ovlab.extensions/v1", "projects": {}}
        assert registry_document()["schema_version"] == registry.RUNTIME_SCHEMA

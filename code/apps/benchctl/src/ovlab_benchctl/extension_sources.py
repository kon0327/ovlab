"""Explicit host-side acquisition of registered extension controls.

Inventory, configuration readers and frozen workers remain read-only. Build and
sync entrypoints call these helpers before deriving their selected recipes.
"""
from .extensions import ExtensionCatalog, ProviderRef


def catalog_for_acquisition(root, *, offline=False):
    catalog = ExtensionCatalog(root, offline=offline)
    return None if catalog.frozen else catalog


def prepare_projects(root, projects=None, *, offline=False, controls=True, acquire=True):
    """Fetch exact registered projects and declared control dependencies only."""
    catalog = catalog_for_acquisition(root, offline=offline)
    if catalog is None:
        return
    for project in dict.fromkeys(catalog.document["projects"] if projects is None else projects):
        manifest = catalog.project_manifest(project, acquire=acquire and not offline)
        if controls:
            for source in dict.fromkeys(source for provider in manifest["providers"].values()
                                        for source in provider.get("control_sources", [])):
                catalog.source_root(f"{project}/{source}", acquire=acquire and not offline)


def prepare_configuration(root, reference, execution_profile=None, *, offline=False):
    """Acquire the explicit configuration/provider closure using normal readers.

    This acquisition-enabled reader exists only for a mutating host build; the
    standard ConfigReferences class never gains implicit network behavior.
    """
    catalog = catalog_for_acquisition(root, offline=offline)
    if catalog is None:
        return
    from .config_bundle import ConfigBundleBuilder
    from .config_references import ConfigReferences
    from .strict_yaml import load
    from .errors import ConfigReferenceError
    prepared = set()

    def project(name):
        if name not in prepared:
            prepare_projects(root, [name], offline=offline)
            prepared.add(name)

    def providers(value):
        if isinstance(value, dict):
            for item in value.values():
                providers(item)
        elif isinstance(value, list):
            for item in value:
                providers(item)
        elif isinstance(value, str) and value.startswith(("plugin:", "module:")) and "://" not in value:
            project(ProviderRef.parse(value).project)

    class AcquiringReferences(ConfigReferences):
        def source(self, reference):
            reference = str(reference)
            if reference.startswith(("plugin://", "module://")):
                project(ExtensionCatalog.config_parts(reference)[1])
            path = super().source(reference)
            if path.is_file() and path.suffix in {".yaml", ".yml"}:
                providers(load(path))
            return path

    builder = ConfigBundleBuilder(root)
    builder.references = AcquiringReferences(root)
    reference = str(reference).removeprefix("configs/")
    kind = load(builder.references.source(reference)).get("kind")
    if kind not in {"experiment", "deployment"}:
        raise ConfigReferenceError("image configuration must be an experiment or deployment")
    builder.build(reference, execution_profile, kind=kind)


def prepare_build_sources(root, roles=None, *, config=None, execution_profile=None, offline=False, dry_run=False):
    if config is not None and not dry_run:
        prepare_configuration(root, config, execution_profile, offline=offline)
    # Qualified roles carry their owner. Bare aliases require discovery, since
    # ownership cannot be inferred safely from the role's spelling.
    projects = None if roles is None and config is None else []
    if roles is not None:
        if any("/" not in role for role in roles):
            projects = None
        else:
            projects = [role.split("/", 1)[0] for role in roles if not role.startswith("@infrastructure/")]
    prepare_projects(root, projects, offline=offline, controls=not dry_run, acquire=not dry_run)


def sync_sources(repository_root, source_ids=None, *, offline=False, dry_run=False, registry=None):
    """Synchronize the requested project-owned sources using one worker catalog."""
    from .policy_plugins import registry_document
    from .plugin_sources import inspect_sources, prepared_sources

    if registry is None:
        registry = registry_document(repository_root)
    if dry_run:
        return [{**row, "action": "verify-or-sync", "side_effects_performed": False}
                for row in inspect_sources(repository_root, source_ids, registry=registry)]
    with prepared_sources(repository_root, source_ids, offline=offline, registry=registry) as rows:
        return rows

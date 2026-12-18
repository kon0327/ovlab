"""Versioned policy discovery. Reading a registry never imports model code."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
import importlib
from pathlib import Path
import re
import sys

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .extensions import ExtensionCatalog
from .registry import RUNTIME_SCHEMA, repository_path
from .runtime_catalog import runtime_document

API_VERSION = "2"
_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")


def registry_document(repository_root=None, *, document=None, offline=None):
    """Get the validated worker view of the selected registration snapshot."""
    root = repository_path(repository_root)
    catalog = ExtensionCatalog(root, document=document, offline=offline)
    return _validate_runtime(runtime_document(catalog))


def _validate_runtime(document):
    if document.get("schema_version") != RUNTIME_SCHEMA:
        raise ConfigSchemaError(f"worker catalog schema_version must be {RUNTIME_SCHEMA}")
    for name in ("sources", "plugins", "builds"):
        if not isinstance(document.get(name), dict):
            raise ConfigSchemaError(f"plugin registry {name} must be a mapping")
        for key in document[name]:
            if name == "plugins" and key.startswith("plugin:policy:"):
                from .extensions import ProviderRef
                ProviderRef.parse(key)
            elif "/" in key:
                from .extensions import ExtensionCatalog
                ExtensionCatalog._owned_ref(key, name)
            elif not _NAME.fullmatch(key):
                raise ConfigSchemaError(f"invalid identifier in plugin registry {name}")
    projects = document.get("projects", {})
    if not isinstance(projects, dict) or any(not _NAME.fullmatch(key) for key in projects):
        raise ConfigSchemaError("plugin projects must be a mapping with valid identifiers")
    for name, project in projects.items():
        if not isinstance(project, dict) or project.get("source_id") not in document["sources"]:
            raise ConfigSchemaError(f"plugin project {name} requires a registered source")
        config_root = project.get("configs_root", "configs")
        if (not isinstance(config_root, str) or Path(config_root).is_absolute()
                or ".." in Path(config_root).parts or "\\" in config_root):
            raise ConfigSchemaError(f"plugin project {name} has an unsafe configuration root")
        aliases = project.get("config_aliases", {})
        catalogs = project.get("checkpoint_catalogs", [])
        if not isinstance(aliases, dict) or not isinstance(catalogs, list):
            raise ConfigSchemaError(f"plugin project {name} has invalid configuration metadata")
        for relative in [*aliases.keys(), *aliases.values(), *catalogs]:
            if (not isinstance(relative, str) or not relative or Path(relative).is_absolute()
                    or ".." in Path(relative).parts or "\\" in relative):
                raise ConfigSchemaError(f"plugin project {name} has an unsafe configuration reference")
    for name, source in document["sources"].items():
        if not isinstance(source, dict) or source.get("kind") not in {"git", "local"}:
            raise ConfigSchemaError(f"source {name} requires kind git or local")
        if source["kind"] == "git":
            if not isinstance(source.get("commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", source["commit"]):
                raise ConfigSchemaError(f"source {name} requires a full lowercase Git commit")
            if not isinstance(source.get("url"), str) or not source["url"] or source["url"].startswith("-"):
                raise ConfigSchemaError(f"source {name} requires a Git URL")
            from .plugin_sources import managed_source_relative
            expected_path = managed_source_relative(name).as_posix()
            if source.get("path", expected_path) != expected_path:
                raise ConfigSchemaError(f"source {name} must use {expected_path}")
        elif not isinstance(source.get("path"), str) or not source["path"]:
            raise ConfigSchemaError(f"local source {name} requires a filesystem path")
    for role, build in document["builds"].items():
        if not isinstance(build, dict) or not all(isinstance(build.get(k), str) and build[k] for k in ("dockerfile", "image")):
            raise ConfigSchemaError(f"build {role} requires dockerfile and image")
        for key in ("sources", "locks"):
            if not isinstance(build.get(key, []), list) or any(not isinstance(v, str) for v in build.get(key, [])):
                raise ConfigSchemaError(f"build {role}.{key} must be a list of strings")
        if set(build.get("sources", [])) - document["sources"].keys():
            raise ConfigSchemaError(f"build {role} references unknown sources")
        for relative in (build["dockerfile"], *build.get("locks", [])):
            candidate = Path(relative)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ConfigSchemaError(f"build {role} paths must stay below the repository")
        if build["image"].startswith("-") or any(c.isspace() for c in build["image"]):
            raise ConfigSchemaError(f"build {role} requires a Docker image reference")
    ids = set()
    document_owners = {}
    profiles = {}
    for config_type, plugin in document["plugins"].items():
        if not isinstance(plugin, dict) or (not config_type.startswith("plugin:policy:") and plugin.get("config_type", config_type) != config_type):
            raise ConfigSchemaError(f"invalid plugin descriptor {config_type}")
        plugin.setdefault("config_type", config_type)
        if "project" in plugin and plugin["project"] not in projects:
            raise ConfigSchemaError(f"plugin {config_type} references an unknown project")
        if not all(isinstance(plugin.get(k), str) and plugin[k] for k in ("id", "family", "runtime_status")):
            raise ConfigSchemaError(f"plugin {config_type} requires id, family and runtime_status")
        if plugin["runtime_status"] not in {"implemented", "experimental", "unavailable"}:
            raise ConfigSchemaError(f"plugin {config_type} has an invalid runtime_status")
        identity = plugin.get("provider_ref", plugin["id"])
        if identity in ids:
            raise ConfigSchemaError(f"duplicate plugin ID {identity}")
        ids.add(identity)
        entrypoint = plugin.get("entrypoint")
        if plugin["runtime_status"] != "unavailable" and (not isinstance(entrypoint, str) or not re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_][\w]*", entrypoint)):
            raise ConfigSchemaError(f"plugin {config_type} requires module:object entrypoint")
        if not isinstance(plugin.get("sources", []), list) or any(not isinstance(v, str) for v in plugin.get("sources", [])) or set(plugin.get("sources", [])) - document["sources"].keys():
            raise ConfigSchemaError(f"plugin {config_type} references unknown sources")
        controls = plugin.get("control_sources", [])
        if (not isinstance(controls, list) or any(not isinstance(value, str) or not value for value in controls)
                or set(controls) - set(plugin.get("sources", []))):
            raise ConfigSchemaError(f"plugin {config_type}.control_sources must select declared sources")
        for key in ("document_kinds", "artifact_forms"):
            if not isinstance(plugin.get(key, []), list) or any(not isinstance(v, str) or not v for v in plugin.get(key, [])):
                raise ConfigSchemaError(f"plugin {config_type}.{key} must be a list of strings")
        for kind in plugin.get("document_kinds", []):
            if kind in document_owners:
                raise ConfigSchemaError(f"document kind {kind!r} is registered by multiple plugins")
            document_owners[kind] = config_type
        deploy = plugin.get("deployment")
        if deploy is not None:
            required = ("profile", "role", "image", "image_env", "policy_service")
            if not isinstance(deploy, dict) or any(not isinstance(deploy.get(k), str) or not deploy[k] for k in required):
                raise ConfigSchemaError(f"plugin {config_type} has invalid deployment metadata")
            if "/" in deploy["role"]:
                from .extensions import ExtensionCatalog
                ExtensionCatalog._owned_ref(deploy["role"], "deployment role")
            if any(not _NAME.fullmatch(deploy[k]) for k in ("profile", "policy_service", "benchmark_service") if k in deploy):
                raise ConfigSchemaError(f"plugin {config_type} has invalid service/profile identifier")
            if deploy["role"] not in document["builds"]:
                raise ConfigSchemaError(f"plugin {config_type} references unknown build role")
            build = document["builds"][deploy["role"]]
            if deploy["image"] != build["image"]:
                raise ConfigSchemaError(f"plugin {config_type} image differs from its build recipe")
            if set(plugin.get("sources", [])) - set(build.get("sources", [])):
                raise ConfigSchemaError(f"plugin {config_type} build omits required plugin sources")
            if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", deploy["image_env"]):
                raise ConfigSchemaError(f"plugin {config_type} requires a valid image environment variable")
            if deploy["policy_service"] == deploy.get("benchmark_service"):
                raise ConfigSchemaError(f"plugin {config_type} policy and benchmark services must differ")
            reserved_services = {"reporting", "export", "dataset-acquire", "checkpoint-finalizer"}
            if {deploy["policy_service"], deploy.get("benchmark_service")} & reserved_services:
                raise ConfigSchemaError(f"plugin {config_type} uses a reserved infrastructure service name")
            if deploy["profile"] in {"reporting", "export", "dataset-acquire", "training", "training-finalize"}:
                raise ConfigSchemaError(f"plugin {config_type} uses a reserved infrastructure profile")
            if deploy["image_env"] in {"OVLAB_BENCHMARK_IMAGE", "OVLAB_REPORTING_IMAGE"}:
                raise ConfigSchemaError(f"plugin {config_type} uses a reserved infrastructure image variable")
            if type(deploy.get("gpu", True)) is not bool:
                raise ConfigSchemaError(f"plugin {config_type}.deployment.gpu must be boolean")
            if not plugin.get("provider_ref") and deploy["profile"] in profiles and profiles[deploy["profile"]] != deploy:
                raise ConfigSchemaError(f"deployment profile {deploy['profile']!r} has conflicting definitions")
            profiles[deploy["profile"]] = deploy
            quantization = deploy.get("quantization", ["none"])
            if not isinstance(quantization, list) or not quantization or any(not isinstance(v, str) or not v for v in quantization):
                raise ConfigSchemaError(f"plugin {config_type} has invalid quantization options")
    return document


def registry_identity(repository_root=None, *, roles=None):
    root = repository_path(repository_root)
    catalog = ExtensionCatalog(root)
    runtime = runtime_document(catalog)
    selected = list(runtime["builds"]) if roles is None else [resolve_build_role(role, runtime) for role in roles]
    providers = [item["provider_ref"] for table in ("plugins", "benchmarks", "datasets")
                 for item in runtime.get(table, {}).values()
                 if item.get("deployment", {}).get("role") in selected and item.get("provider_ref")]
    return catalog.snapshot(provider_refs=providers, build_refs=selected).sha256


@dataclass
class LoadedPolicyPlugin:
    descriptor: dict
    repository_root: Path
    registry: dict

    def expose_sources(self):
        """Make only this integration's Python control packages importable."""
        # Sources contain Python packages without changing the host environment.
        # Installed packages remain the normal path inside isolated images.
        candidates = []
        project_candidates = []
        project = self.descriptor.get("project")
        if project:
            from .plugin_projects import project_root
            path = project_root(project, self.repository_root, self.registry)
            for candidate in (path, path / "src"):
                if candidate.is_dir() and str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
                candidates.append(candidate)
                project_candidates.append(candidate)
        for name in self.descriptor.get("sources", []):
            if project and name == self.registry["projects"][project]["source_id"]:
                continue
            if project and name not in self.descriptor.get("control_sources", []):
                # Upstreams belong to image builds. Planning exposes only the
                # adapter and explicit control dependencies, never external/.
                continue
            source = self.registry["sources"][name]
            from .plugin_sources import _destination
            path = _destination(self.repository_root, name)
            if name in self.descriptor.get("control_sources", []):
                from .plugin_projects import control_source_root
                path = control_source_root(name, self.repository_root, self.registry)
            elif source["kind"] == "local":
                original = Path(source["path"]).expanduser()
                if not original.is_absolute(): original = self.repository_root / original
                if original.is_dir(): path = original
            for candidate in (path, path / "src"):
                if candidate.is_dir() and str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
                candidates.append(candidate)
        # Upstream model libraries cannot shadow the adapter's own namespace.
        for candidate in project_candidates:
            if candidate.is_dir():
                if str(candidate) in sys.path:
                    sys.path.remove(str(candidate))
                sys.path.insert(0, str(candidate))
        return candidates

    @cached_property
    def implementation(self):
        entrypoint = self.descriptor.get("entrypoint")
        if not entrypoint:
            raise ConfigCompatibilityError(f"plugin {self.descriptor['id']} is unavailable")
        candidates = self.expose_sources()
        module, attribute = entrypoint.split(":")
        try:
            loaded = importlib.import_module(module)
            implementation = getattr(loaded, attribute)
        except (ImportError, AttributeError) as exc:
            raise ConfigReferenceError(f"cannot load plugin {self.descriptor['id']} ({entrypoint}): {exc}; sync its sources and install its runtime dependencies") from exc
        self.verify_loaded_module(loaded, entrypoint, candidates=candidates)
        if isinstance(implementation, type):
            try:
                implementation = implementation()
            except TypeError as exc:
                raise ConfigCompatibilityError(f"plugin {self.descriptor['id']} must be a concrete zero-argument PolicyPlugin class") from exc
        from ovlab_policy_sdk.plugin import PolicyPlugin
        if not isinstance(implementation, PolicyPlugin):
            raise ConfigCompatibilityError(f"plugin {self.descriptor['id']} must inherit PolicyPlugin")
        declared_api = self.descriptor.get("api_version")
        implementation_api = getattr(implementation, "api_version", None)
        if declared_api != PolicyPlugin.api_version or implementation_api != PolicyPlugin.api_version:
            raise ConfigCompatibilityError(
                f"plugin {self.descriptor['id']} has unsupported policy API "
                f"(registered={declared_api!r}, implementation={implementation_api!r}); "
                f"supported API is {PolicyPlugin.api_version!r}"
            )
        for method in ("validate_policy", "resolve_settings", "create_adapter", "identity"):
            if not callable(getattr(implementation, method, None)):
                raise ConfigCompatibilityError(f"plugin {self.descriptor['id']} is missing API method {method}")
        return implementation


    def verify_loaded_module(self, loaded, entrypoint, *, candidates=None):
        module = entrypoint.split(":", 1)[0]
        candidates = self.expose_sources() if candidates is None else candidates
        # Python caches modules process-wide. A different registration must not
        # silently reuse an implementation imported from another source tree.
        expected = []
        for candidate in candidates:
            module_path = candidate.joinpath(*module.split("."))
            expected.extend(p.resolve() for p in (module_path.with_suffix(".py"), module_path / "__init__.py") if p.is_file())
        if self.descriptor.get("project") and not expected:
            raise ConfigReferenceError(f"plugin {self.descriptor['id']} entrypoint is missing from its selected sources")
        if expected and Path(getattr(loaded, "__file__", "")).resolve() not in expected:
            same_source = False
            if self.descriptor.get("project"):
                from .plugin_sources import tree_identity
                loaded_file = Path(getattr(loaded, "__file__", "")).resolve()
                namespace = module.split(".")[0]
                loaded_package = next((parent for parent in loaded_file.parents if parent.name == namespace), None)
                for candidate in candidates:
                    package = candidate / namespace
                    if loaded_package is not None and package.is_dir():
                        same_source = tree_identity(package) == tree_identity(loaded_package)
                    elif len(module.split(".")) == 1 and package.with_suffix(".py").is_file() and loaded_file.is_file():
                        same_source = package.with_suffix(".py").read_bytes() == loaded_file.read_bytes()
                    if same_source:
                        break
            if not same_source:
                raise ConfigCompatibilityError(f"plugin {self.descriptor['id']} was imported from a different source; restart the process with the selected registry")


def plugin_project_root(project_id, repository_root=None):
    from .plugin_projects import project_root
    root = repository_path(repository_root)
    return project_root(project_id, root, registry_document(root))


def plugin_config_roots(repository_root=None):
    return ExtensionCatalog(repository_path(repository_root)).config_roots(category="plugin")


def plugin_config_path(reference, repository_root=None):
    from urllib.parse import urlsplit
    parsed = urlsplit(reference)
    if (parsed.scheme != "plugin" or not _NAME.fullmatch(parsed.netloc) or parsed.query or parsed.fragment
            or "\\" in parsed.path or "%" in parsed.path):
        raise ConfigReferenceError(f"invalid plugin configuration reference: {reference}")
    roots = plugin_config_roots(repository_root)
    if parsed.netloc not in roots:
        raise ConfigReferenceError(f"unknown plugin project in configuration: {parsed.netloc}")
    relative = Path(parsed.path.lstrip("/"))
    root = roots[parsed.netloc]
    path = (root / relative).resolve()
    if ".." in relative.parts or not path.is_relative_to(root):
        raise ConfigReferenceError(f"plugin configuration escapes its root: {reference}")
    return path


def plugin_config_alias(reference, repository_root=None):
    selected = str(reference).removeprefix("configs/")
    matches = []
    for name, metadata in registry_document(repository_root).get("projects", {}).items():
        target = metadata.get("config_aliases", {}).get(selected)
        if target is not None:
            matches.append(f"plugin://{name}/{target}")
    if len(set(matches)) > 1:
        raise ConfigCompatibilityError(f"ambiguous plugin configuration alias: {reference}")
    return matches[0] if matches else None


def registered_plugins(repository_root=None):
    root = repository_path(repository_root)
    document = registry_document(root)
    return [LoadedPolicyPlugin(deepcopy(d), root, document) for d in document["plugins"].values()]


def plugin_for_type(config_type, repository_root=None, *, provider=None):
    if provider is not None:
        root = repository_path(repository_root)
        catalog = ExtensionCatalog(root)
        selected = catalog.resolve_provider(provider, expected_kind="policy")
        if selected.descriptor.get("config_type") != config_type:
            raise ConfigCompatibilityError(f"policy type {config_type!r} differs from its selected provider {provider}")
        document = _validate_runtime(runtime_document(catalog, projects=[selected.ref.project]))
        if provider not in document["plugins"]:
            raise ConfigReferenceError(f"selected policy is missing from worker catalog: {provider}")
        return LoadedPolicyPlugin(deepcopy(document["plugins"][provider]), root, document)
    plugins = registered_plugins(repository_root)
    matches = [plugin for plugin in plugins
               if plugin.descriptor["config_type"] == config_type
               and (provider is None or plugin.descriptor.get("provider_ref") == provider)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ConfigSchemaError(f"ambiguous policy type {config_type!r}; select its qualified provider")
    raise ConfigSchemaError(f"unknown policy type {config_type!r}; register its plugin first")


def checkpoint_validator(entry, repository_root=None, *, registry=None):
    """Select one declared validator, preferring the checkpoint's method owner."""
    root = repository_path(repository_root)
    registry = registry_document(root) if registry is None else registry
    candidates = [descriptor for descriptor in registry["plugins"].values() if descriptor.get("entrypoint")]
    identities = registry.get("source_identities")
    if identities is not None:
        candidates = [descriptor for descriptor in candidates
                      if not descriptor.get("project") or
                      registry["projects"][descriptor["project"]]["source_id"] in identities]
    family = entry.get("method", {}).get("family")
    form = entry.get("artifact", {}).get("form")
    matches = [descriptor for descriptor in candidates if family and descriptor["family"] == family]
    if not matches:
        matches = [descriptor for descriptor in candidates if form in descriptor.get("artifact_forms", [])]
    return LoadedPolicyPlugin(deepcopy(matches[0]), root, registry) if matches else None


def plugin_for_profile(profile, repository_root=None):
    for plugin in registered_plugins(repository_root):
        if plugin.descriptor.get("deployment", {}).get("profile") == profile:
            return plugin
    raise ConfigSchemaError(f"unknown deployment profile {profile!r}")


def call_plugin(plugin, method, *args, **kwargs):
    """Translate SDK failures at the orchestration boundary."""
    from ovlab_policy_sdk.plugin import (PolicyPluginValidationError, PolicyPluginCompatibilityError, PolicyPluginReferenceError)
    try:
        return getattr(plugin.implementation, method)(*args, **kwargs)
    except PolicyPluginValidationError as exc:
        raise ConfigSchemaError(str(exc)) from exc
    except PolicyPluginCompatibilityError as exc:
        raise ConfigCompatibilityError(str(exc)) from exc
    except PolicyPluginReferenceError as exc:
        raise ConfigReferenceError(str(exc)) from exc


def plugin_for_document(kind, repository_root=None):
    return next((p for p in registered_plugins(repository_root) if kind in p.descriptor.get("document_kinds", [])), None)


def resolve_build_role(role, registry):
    """Accept a qualified role, or an unambiguous local convenience alias."""
    if role in registry["builds"]:
        return role
    matches = [key for key in registry["builds"] if key.rsplit("/", 1)[-1] == role]
    if len(matches) != 1:
        raise ConfigReferenceError(f"image role {role!r} is unknown or ambiguous; use project/role")
    return matches[0]

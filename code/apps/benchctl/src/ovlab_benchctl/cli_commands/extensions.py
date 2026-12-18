"""Plugin and module registration, inspection, acquisition and building."""

from __future__ import annotations

import os
from pathlib import Path

from ..command_protocol import CliUsageError
from . import shared


def register(commands):
    plugin = commands.add_parser("plugin", help="register, inspect, check, sync and build plugin projects")
    plugin.set_defaults(handler=_plugin)
    plugin_commands = plugin.add_subparsers(dest="plugin_command", required=True)
    registration = plugin_commands.add_parser("register", help="register a standalone local or pinned Git plugin project")
    registration.add_argument("source", help="local project directory or Git repository URL")
    registration.add_argument("--commit", help="full immutable Git commit for a remote project")
    registration.add_argument("--registry", help="destination user registry (default configs/extensions/registry.json)")
    registration.add_argument("--dry-run", action="store_true")
    shared.output_options(registration)
    update = plugin_commands.add_parser("update", help="validate and update one Git pin in an explicit user registry")
    update.add_argument("plugin")
    update.add_argument("--commit", required=True)
    update.add_argument("--expect-commit", required=True)
    update.add_argument("--registry", required=True)
    update.add_argument("--dry-run", action="store_true")
    shared.output_options(update)
    for name, help_text in (
        ("list", "list registered projects without model imports"),
        ("inspect", "inspect project variants, capabilities and sources"),
        ("check", "check project templates and SDK control API without loading a model"),
        ("sync", "materialize development sources into external/"),
        ("build", "build project images from registered recipes"),
    ):
        command = plugin_commands.add_parser(name, help=help_text)
        if name != "list":
            optional = name in {"sync", "build"}
            command.add_argument("plugin", nargs="?" if optional else None,
                                 help="plugin project ID" + ("; omit to select all" if optional else ""))
        command.add_argument("--registry", help="registry JSON path (also OVLAB_EXTENSION_REGISTRY)")
        if name in {"check", "sync", "build"}:
            command.add_argument("--offline", action="store_true")
        if name in {"sync", "build"}:
            command.add_argument("--dry-run", action="store_true")
        if name == "sync":
            command.add_argument("--controls-only", action="store_true",
                                 help="acquire project manifests and SDK controls into the ignored cache; leave external/ untouched")
        if name == "build":
            command.add_argument("--config", help="experiment/deployment configuration to resolve and include in the image")
            command.add_argument("--execution-profile", help="execution profile included with --config")
            sources = command.add_mutually_exclusive_group()
            sources.add_argument("--isolated-sources", dest="isolated_sources", action="store_true", default=True,
                                 help="fetch/copy registered sources into a temporary context (default)")
            sources.add_argument("--workspace-sources", dest="isolated_sources", action="store_false",
                                 help="sync and build from the development external/ workspace")
        shared.output_options(command)

    module = commands.add_parser("module", help="register, check, freeze and build functionality modules")
    module.set_defaults(handler=_module)
    module_commands = module.add_subparsers(dest="module_command", required=True)
    for operation in ("list", "inspect", "check", "register", "update"):
        command = module_commands.add_parser(operation)
        if operation == "register":
            command.add_argument("source")
            command.add_argument("--commit")
            command.add_argument("--dry-run", action="store_true")
        elif operation != "list":
            command.add_argument("module")
            if operation == "update":
                command.add_argument("--commit", required=True)
                command.add_argument("--expect-commit", required=True)
                command.add_argument("--dry-run", action="store_true")
        command.add_argument("--registry", required=operation == "update")
        shared.output_options(command)
    module_freeze = module_commands.add_parser("freeze", help="persist selected module code/configs for offline execution")
    module_freeze.add_argument("--provider", action="append", default=[], help="qualified module provider; repeat to select several")
    module_freeze.add_argument("--config", action="append", default=[], help="module:// or local config; repeat to select several")
    from ..module_artifacts import MODULE_PURPOSE_KINDS
    module_freeze.add_argument("--purpose", choices=MODULE_PURPOSE_KINDS, required=True)
    module_freeze.add_argument("--store", required=True, help="durable content-addressed artifact directory")
    module_freeze.add_argument("--registry")
    module_freeze.add_argument("--acquire", action="store_true", help="explicitly acquire selected pinned project sources")
    shared.output_options(module_freeze)
    module_verify = module_commands.add_parser("verify", help="verify an immutable module artifact and its complete inventory")
    module_verify.add_argument("artifact")
    shared.output_options(module_verify)
    module_build = module_commands.add_parser("build", help="compose a selected module artifact over an execution-role image")
    module_build.add_argument("artifact")
    module_build.add_argument("--base-image", required=True, help="existing local role image; resolved to its immutable ID")
    module_build.add_argument("--image", required=True, help="derived output image tag")
    module_build.add_argument("--offline", action="store_true")
    module_build.add_argument("--dry-run", action="store_true")
    shared.output_options(module_build)


def _plugin(args):
    if args.plugin_command == "update":
        from ..plugin_projects import update_extension_project
        return update_extension_project(shared.repository_root(), args.plugin, commit=args.commit,
            expected_commit=args.expect_commit, registry_path=args.registry,
            dry_run=args.dry_run)
    if args.plugin_command == "register":
        from ..plugin_projects import register_extension_project
        return register_extension_project(shared.repository_root(), args.source, commit=args.commit,
                                registry_path=args.registry, dry_run=args.dry_run)
    from ..plugin_catalog import check_project, inspect_project, list_projects, project_roles, project_sources
    from ..extension_sources import sync_sources
    from ..plugin_build import build_images
    from ..policy_plugins import registry_document
    from ..registry import registry_scope
    root = shared.repository_root()
    values = dict(os.environ)
    if args.registry:
        path = Path(args.registry).expanduser()
        values["OVLAB_EXTENSION_REGISTRY"] = str(path if path.is_absolute() else root / path)
    with registry_scope(root, values, offline=getattr(args, "offline", False) or getattr(args, "dry_run", False)):
        selection = getattr(args, "plugin", None)
        if args.plugin_command == "list":
            result = list_projects(root)
        elif args.plugin_command == "inspect":
            result = inspect_project(root, selection)
        elif args.plugin_command == "check":
            result = check_project(root, selection)
        else:
            from ..extension_sources import prepare_projects
            prepare_projects(root, [selection] if selection else None, offline=args.offline,
                             controls=not args.dry_run, acquire=not args.dry_run)
            registry = registry_document(root)
            if args.plugin_command == "sync":
                if args.controls_only:
                    result = [inspect_project(root, project) for project in registry["projects"]
                              if selection is None or selection == project]
                else:
                    sources = project_sources(registry, selection) if selection else None
                    result = sync_sources(root, sources, offline=args.offline, dry_run=args.dry_run, registry=registry)
            else:
                roles = project_roles(registry, selection)
                if selection and not roles:
                    raise CliUsageError(f"plugin project {selection!r} has no runnable image recipe")
                result = build_images(root, roles, offline=args.offline, dry_run=args.dry_run,
                                      isolated_sources=args.isolated_sources, config=args.config,
                                      execution_profile=args.execution_profile) if roles else []
        return result


def _module(args):
    if args.module_command == "verify":
        from ..module_artifacts import verify_module_artifact
        artifact = verify_module_artifact(args.artifact)
        return {"artifact_id": artifact.artifact_id, "path": str(artifact.path),
                "purpose": artifact.purpose, "integrity": "verified"}
    if args.module_command == "build":
        from ..module_build import build_module_image
        return build_module_image(args.artifact, base_image=args.base_image, image=args.image,
                                  offline=args.offline, dry_run=args.dry_run)
    from ..plugin_catalog import list_projects, inspect_project, check_project
    from ..plugin_projects import register_extension_project
    from ..registry import registry_scope
    root = shared.repository_root()
    values = dict(os.environ)
    if args.registry:
        values["OVLAB_EXTENSION_REGISTRY"] = args.registry
    with registry_scope(root, values):
        if args.module_command == "register":
            result = register_extension_project(root, args.source, commit=args.commit,
                registry_path=args.registry, dry_run=args.dry_run, category="module")
        elif args.module_command == "update":
            from ..plugin_projects import update_extension_project
            result = update_extension_project(root, args.module, commit=args.commit,
                expected_commit=args.expect_commit, registry_path=args.registry,
                dry_run=args.dry_run, category="module")
        elif args.module_command == "list":
            result = list_projects(root, category="module")
        elif args.module_command == "inspect":
            result = inspect_project(root, args.module, category="module")
        elif args.module_command == "freeze":
            from ..extensions import ExtensionCatalog, ProviderRef
            from ..module_artifacts import MODULE_PURPOSE_KINDS, freeze_module_artifact
            from ..module_catalog import load_module, load_module_config
            from ..registry import registry_path
            catalog = ExtensionCatalog(root, registry_path=registry_path(root))
            providers = list(args.provider)
            configs = {}
            selected_kind = MODULE_PURPOSE_KINDS[args.purpose]
            for reference in providers:
                ref = ProviderRef.parse(reference)
                if ref.category != "module" or ref.kind != selected_kind:
                    raise CliUsageError(f"{args.purpose} artifacts require explicit module:{selected_kind} providers")
            # Acquisition is explicit and applies only to selected providers
            # or configuration owners; discovery never pulls unrelated code.
            if args.acquire:
                for reference in providers:
                    catalog.resolve_provider(reference, acquire=True)
                for reference in args.config:
                    if reference.startswith("module://"):
                        catalog.config_path(reference, acquire=True)
            for reference in args.config:
                document = load_module_config(catalog, reference, expected_kind=selected_kind,
                                              acquire=args.acquire)
                provider = document["provider"]
                if provider in configs:
                    raise CliUsageError(f"multiple configurations select module provider {provider}")
                configs[provider] = document
                providers.append(provider)
            if not providers:
                raise CliUsageError("module freeze requires --provider or --config")
            for reference in dict.fromkeys(providers):
                load_module(catalog, reference, acquire=args.acquire)
            artifact = freeze_module_artifact(catalog, providers, args.store,
                                             purpose=args.purpose, configs=configs, acquire=args.acquire)
            result = {"artifact_id": artifact.artifact_id, "path": str(artifact.path),
                      "purpose": artifact.purpose, "sha256": artifact.sha256,
                      "providers": sorted(set(providers)), "integrity": "verified"}
        else:
            result = check_project(root, args.module, category="module")
    return result

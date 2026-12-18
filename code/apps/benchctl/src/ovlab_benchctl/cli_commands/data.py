"""Data lifecycle operations and dataset management."""

from __future__ import annotations

import argparse
import sys

from ..command_protocol import CliUsageError
from . import shared


def confirm_data_operation(args, preview: dict[str, object]) -> bool:
    if args.dry_run or args.yes:
        return True
    if args.json:
        raise CliUsageError("destructive JSON-mode data operations require --yes or --dry-run")
    if not sys.stdin.isatty():
        raise CliUsageError("data operation requires an interactive terminal, --yes, or --dry-run")
    action = str(preview["action"])
    phrase = f"{action.upper()} ALL" if args.all_data else action.upper()
    sys.stderr.write(
        f"ovlab: {action} will affect {preview['target_count']} item(s). "
        f"Type {phrase!r} to continue: "
    )
    sys.stderr.flush()
    return sys.stdin.readline().strip() == phrase


def register(commands):
    data = commands.add_parser(
        "data", help="list, archive, and safely delete runs, reports, and exports"
    )
    data.set_defaults(handler=_data)
    data_commands = data.add_subparsers(dest="data_command", required=True)
    data_list = data_commands.add_parser(
        "list", help="list active or archived runs, reports, and exports"
    )
    data_kind = data_list.add_mutually_exclusive_group()
    data_kind.add_argument("_pos_kind", nargs="?", metavar="KIND", choices=("runs", "reports", "exports", "all"))
    data_kind.add_argument("--kind", choices=("runs", "reports", "exports", "all"), default="all")
    data_list.add_argument("--archived", action="store_true", help="list OVLAB_DATA_ROOT/archive instead of active data")
    shared.output_options(data_list)
    for action in ("archive", "delete"):
        command = data_commands.add_parser(action, help=f"{action} selected canonical data")
        command.add_argument("data_target", nargs="?", metavar="TARGET", help="typed selector: run:ID, report:ID or export:TYPE:ID")
        selectors = command.add_mutually_exclusive_group()
        selectors.add_argument(
            "--run", dest="run_id", metavar="RUN_ID_OR_HASH",
            help="run ID/hash; prefix train: or evaluate: when IDs collide",
        )
        selectors.add_argument(
            "--report", dest="report_id", metavar="REPORT_ID",
            help="benchmark RUN_ID/RUN_HASH, or training:TRAINING_RUN_ID/RUN_HASH",
        )
        selectors.add_argument(
            "--export", dest="export_id", metavar="EXPORT_ID",
            help="isolated:RUN_ID_OR_HASH or grouped:GROUP_ID",
        )
        selectors.add_argument(
            "--all", dest="all_data", action="store_true",
            help="select all runs, reports, and exports; incomplete entries require --force",
        )
        command.add_argument("--dry-run", action="store_true", help="show the exact selection without changing files")
        command.add_argument("--yes", action="store_true", help="confirm the operation non-interactively")
        command.add_argument(
            "--force", action="store_true",
            help=f"allow {action} of active or incomplete artifacts; path safety checks remain enforced",
        )
        shared.output_options(command)

    dataset = commands.add_parser("dataset", help="resolve, acquire, prepare, and verify immutable datasets")
    dataset.set_defaults(handler=_dataset)
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_providers = dataset_commands.add_parser("providers", help="list registered dataset bridges without model imports")
    shared.output_options(dataset_providers)
    dataset_resolve = dataset_commands.add_parser("resolve", help="resolve a known benchmark dataset without downloading")
    dataset_resolve.add_argument("--benchmark", required=True, help="registered dataset provider ID")
    shared.primary_argument(dataset_resolve, "--suite", "suite", "SUITE")
    shared.output_options(dataset_resolve)
    dataset_fetch = dataset_commands.add_parser("fetch", help="explicitly acquire and prepare a verified dataset")
    dataset_fetch.add_argument("--source", required=True, help="registered dataset provider ID")
    shared.primary_argument(dataset_fetch, "--name", "name", "NAME")
    dataset_fetch.add_argument("--version", default="1")
    dataset_fetch.add_argument("--url")
    dataset_fetch.add_argument("--sha256")
    dataset_fetch.add_argument("--archive", default="auto", choices=("auto", "none", "zip", "tar", "tar.gz", "tgz", "tar.zst"))
    dataset_fetch.add_argument("--format", dest="preparation")
    dataset_fetch.add_argument("--allow-local-http", action="store_true", help=argparse.SUPPRESS)
    shared.output_options(dataset_fetch)
    dataset_import = dataset_commands.add_parser("import", help="copy and register an existing local dataset immutably")
    dataset_import.add_argument("--name", required=True)
    dataset_import.add_argument("--version", required=True)
    shared.primary_argument(dataset_import, "--path", "path", "PATH")
    dataset_import.add_argument("--format", dest="preparation")
    shared.output_options(dataset_import)
    dataset_prepare = dataset_commands.add_parser("prepare", help="verify the selected immutable preparation")
    shared.primary_argument(dataset_prepare, "--dataset", "dataset_id", "DATASET")
    dataset_prepare.add_argument("--format", dest="preparation", required=True)
    shared.output_options(dataset_prepare)
    dataset_list = dataset_commands.add_parser("list", help="list locally ready immutable datasets")
    shared.output_options(dataset_list)
    dataset_inspect = dataset_commands.add_parser("inspect", help="inspect one immutable dataset manifest")
    shared.primary_argument(dataset_inspect, "--dataset", "dataset_id", "DATASET")
    shared.output_options(dataset_inspect)
    dataset_verify = dataset_commands.add_parser("verify", help="verify dataset bytes without network access")
    shared.primary_argument(dataset_verify, "--dataset", "dataset_id", "DATASET")
    shared.output_options(dataset_verify)


def _data(args):
    if args.data_command in {"archive", "delete"}:
        selected = (args.run_id, args.report_id, args.export_id, args.all_data)
        if args.data_target is not None:
            if any(selected):
                raise CliUsageError("use a typed TARGET or a selector flag, not both")
            kind, separator, value = args.data_target.partition(":")
            if not separator or not value or kind not in {"run", "report", "export"}:
                raise CliUsageError("data TARGET must be run:ID, report:ID or export:TYPE:ID")
            setattr(args, {"run": "run_id", "report": "report_id", "export": "export_id"}[kind], value)
        elif not any(selected):
            raise CliUsageError("data operation requires a typed TARGET, a selector flag or --all")
    app = shared.application()
    if args.data_command == "list":
        return app.data_list(
            kind=args.kind, archived=args.archived, detail=args.detail,
        )
    selector = {
        "run_id": args.run_id, "report_id": args.report_id,
        "export_id": args.export_id,
        "all_data": args.all_data,
    }
    force = args.force
    preview = app.data_preview(args.data_command, force=force, **selector)
    if args.dry_run:
        return preview
    if not confirm_data_operation(args, preview):
        return {**preview, "status": "cancelled", "dry_run": False}
    result = (
        app.data_archive(force=force, **selector)
        if args.data_command == "archive" else app.data_delete(force=force, **selector)
    )
    return result


def _dataset(args):
    app = shared.application()
    if args.dataset_command == "providers":
        return app.dataset_providers()
    if args.dataset_command == "resolve":
        return app.dataset_resolve(source=args.benchmark, name=args.suite)
    if args.dataset_command == "fetch":
        return app.dataset_fetch(
            source=args.source, name=args.name, version=args.version,
            url=args.url, sha256=args.sha256, archive=args.archive,
            preparation=args.preparation, allow_dataset_download=True,
            allow_local_http=args.allow_local_http,
        )
    if args.dataset_command == "import":
        return app.dataset_import(
            name=args.name, version=args.version, path=args.path,
            preparation=args.preparation,
        )
    if args.dataset_command == "prepare":
        return app.dataset_prepare(args.dataset_id, args.preparation)
    if args.dataset_command == "list":
        return app.dataset_list()
    if args.dataset_command == "inspect":
        return app.dataset_inspect(args.dataset_id)
    return app.dataset_verify(args.dataset_id)

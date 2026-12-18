"""Generation and verification of reports and exports."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..command_protocol import CliUsageError
from . import shared


def register(commands):
    report = commands.add_parser(
        "report", help="create and verify reports and exports",
        usage="%(prog)s RUN_OR_EXPERIMENT_ID [--detail | --json]\n       %(prog)s {publish,profiles,verify,recompute} ...",
        epilog="Export a run or experiment automatically: ovlab report RUN_OR_EXPERIMENT_ID",
    )
    report.set_defaults(handler=_report)
    report_commands = report.add_subparsers(dest="report_command", required=True, metavar="{publish,profiles,verify,recompute}")
    recompute = report_commands.add_parser("recompute", help="audit recorded episode and task metrics from immutable traces")
    recompute.add_argument("run_path", metavar="RUN", help="evaluation run ID, path or hash")
    shared.output_options(recompute)
    auto = report_commands.add_parser("auto", help="export a run or all runs in an experiment")
    auto.add_argument("reference", help="run ID, run hash, or completed experiment ID")
    auto.add_argument("--config", help="explicit report module configuration")
    shared.output_options(auto)
    publish = report_commands.add_parser(
        "publish", help="publish the HTML report and isolated export for one finalized run",
    )
    shared.primary_argument(publish, "--run", "run_id", "RUN", help="canonical run ID, path or hash")
    publish.add_argument("--config", help="explicit report module config; otherwise use the run selection")
    publish.add_argument("--task", help="optional canonical task ID for the report")
    publish.add_argument(
        "--report-enabled", choices=("true", "false"), default="true",
        help="generate derived HTML in addition to the always-generated isolated export",
    )
    shared.output_options(publish)
    verify_report = report_commands.add_parser("verify", help="verify a derived report and its canonical inputs")
    shared.primary_argument(verify_report, "--run", "run_id", "RUN", help="canonical run ID, path or hash")
    verify_report.add_argument("--build")
    shared.output_options(verify_report)
    overview = report_commands.add_parser("overview", help=argparse.SUPPRESS)
    overview.add_argument("--plan", required=True)
    overview.add_argument("--result", required=True)
    overview.add_argument("--output", required=True)
    overview.add_argument("--config", required=True)
    shared.output_options(overview)
    profiles = report_commands.add_parser("profiles", help="list registered report module profiles")
    shared.output_options(profiles)

    export = commands.add_parser("export", help="generate readable isolated or grouped exports from canonical runs")
    export.set_defaults(handler=_export)
    export_commands = export.add_subparsers(dest="export_command", required=True)
    isolated = export_commands.add_parser("isolated", help="export one complete run or one episode")
    shared.primary_argument(isolated, "--run", "run_id", "RUN", help="canonical run ID, path or hash")
    isolated.add_argument("--category", choices=("evaluate", "train"), default="evaluate")
    isolated.add_argument("--episode", dest="episode_id", help="optional canonical episode ID")
    isolated.add_argument("--config", help="report module configuration")
    shared.output_options(isolated)
    grouped = export_commands.add_parser("grouped", help="compare an explicitly selected group of runs")
    grouped.add_argument("group_targets", nargs="*", metavar="TARGET", help="group name followed by run IDs")
    grouped.add_argument("--name", help="group name; otherwise the first positional target")
    grouped.add_argument("--category", choices=("evaluate", "train"), default="evaluate")
    selectors = grouped.add_mutually_exclusive_group()
    selectors.add_argument("--all-runs", action="store_true", help="select every compatible completed run")
    selectors.add_argument("--same-model-as", metavar="RUN_REFERENCE", help="select runs with the same model/checkpoint as RUN_ID or RUN_HASH")
    selectors.add_argument("--runs", nargs="+", metavar="RUN_REFERENCE", help="select these run IDs or displayed hashes manually")
    grouped.add_argument("--suite", help="optional benchmark-suite filter")
    grouped.add_argument("--config", help="report module configuration")
    shared.output_options(grouped)
    export_verify = export_commands.add_parser("verify", help="verify an export build and source checksums")
    export_verify.add_argument("--kind", choices=("isolated", "grouped"), default="grouped")
    export_verify.add_argument("--category", choices=("evaluate", "train"), default="evaluate")
    export_selector = export_verify.add_mutually_exclusive_group(required=True)
    export_selector.add_argument("_pos_export_name", nargs="?", metavar="NAME", help="group name or isolated run ID")
    export_selector.add_argument("--name", dest="export_name", help="alias for NAME")
    shared.output_options(export_verify)
    # Compatibility entry points remain available to existing workflows, while
    # the public interface automatically selects exports via `report TARGET`.
    report_commands._choices_actions = [action for action in report_commands._choices_actions
                                        if action.dest in {"publish", "profiles", "verify", "recompute"}]


def _report(args):
    if args.report_command == "auto":
        from ..report_auto import generate_report
        return generate_report(args.reference, repository_root=shared.repository_root(), config=args.config)
    app = shared.application()
    if args.report_command == "overview":
        from ..report_workflow import render_workflow_overview
        from ovlab_runner.canonical_readers import read_json
        return render_workflow_overview(app.repository_root, app.environment,
            read_json(Path(args.plan)), read_json(Path(args.result)), Path(args.output),
            reporting={"config": args.config})
    if args.report_command == "recompute":
        return app.recompute_metrics(args.run_path)
    if args.report_command == "profiles":
        return app.report_profiles()
    if args.report_command == "publish":
        return app.report_publish(args.run_id, args.config,
            report_enabled=args.report_enabled == "true", task_id=args.task)
    if args.report_command == "verify":
        return app.report_verify(args.run_id, build_id=args.build)
    raise AssertionError("unhandled report command")


def _export(args):
    if args.export_command == "grouped":
        targets = list(args.group_targets)
        if args.name is None:
            if not targets:
                raise CliUsageError("export grouped requires a group NAME")
            args.name = targets.pop(0)
        if targets:
            if args.runs or args.all_runs or args.same_model_as:
                raise CliUsageError("use positional RUNs or a selector flag, not both")
            args.runs = targets
        if not (args.runs or args.all_runs or args.same_model_as):
            raise CliUsageError("export grouped requires RUNs or a selector flag")
    app = shared.application()
    category = getattr(args, "category", "evaluate")
    if args.export_command == "isolated":
        return app.export_isolated(args.run_id, episode_id=args.episode_id,
            config=args.config, category=category)
    if args.export_command == "grouped":
        return app.export_grouped(args.name, all_runs=args.all_runs, run_ids=args.runs or (),
            same_model_as=args.same_model_as, suite=args.suite,
            config=args.config, category=category)
    return app.export_verify(args.kind, args.export_name, category=category)

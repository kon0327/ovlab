"""Training, ablation and checkpoint commands."""

from __future__ import annotations

import sys
from pathlib import Path

from ..command_protocol import CliUsageError
from . import shared


def register(commands):
    train = commands.add_parser("train", help="validate, plan, execute, and inspect isolated training")
    train.set_defaults(handler=_train)
    train_commands = train.add_subparsers(dest="train_command", required=True)
    train_profiles = train_commands.add_parser("profiles", help="list portable training profiles")
    shared.output_options(train_profiles)
    train_validate = train_commands.add_parser("validate", help="strictly validate a profile without resolving resources")
    shared.primary_argument(train_validate, "--profile", "profile", "PROFILE")
    shared.output_options(train_validate)
    train_plan = train_commands.add_parser("plan", help="resolve immutable resources without model initialization")
    shared.primary_argument(train_plan, "--profile", "profile", "PROFILE")
    shared.output_options(train_plan)
    train_run = train_commands.add_parser("run", help="run an isolated offline trainer and finalize its checkpoint")
    train_run.add_argument("target", metavar="TARGET", help="training YAML name/path in experiments/training")
    train_run.add_argument("--allow-dataset-download", action="store_true")
    train_run.add_argument("--report-config", help="independent report module configuration")
    train_run.add_argument("--dry-run", action="store_true", help="resolve the training plan without starting a trainer")
    train_run.add_argument("--resume-run", metavar="RUN", help="continue an existing run with periodic checkpoints")
    for command in (train_validate, train_plan, train_run):
        command.add_argument("--fit-action-normalization", action="store_true", help="fit frozen action q01/q99 from training episodes only (requires dataset.partition)")
    shared.output_options(train_run)
    ablate = train_commands.add_parser("ablate", help="validate, resolve, or materialize a shared ablation suite")
    ablate_commands = ablate.add_subparsers(dest="ablate_command", required=True)
    for operation in ("validate", "plan", "materialize", "run"):
        command = ablate_commands.add_parser(operation, help=f"{operation} an ablation suite of ordinary training profiles")
        shared.primary_argument(command, "--suite", "suite", "SUITE")
        command.add_argument("--fit-action-normalization", action="store_true", help="fit one consistent train-only action normalization contract across all variants")
        if operation in {"materialize", "run"}:
            command.add_argument("--output", required=True, help="new directory for immutable resolved profiles and plan")
        shared.output_options(command)
    for command_name in ("status", "inspect", "verify"):
        command = train_commands.add_parser(command_name, help=f"{command_name} a canonical training run")
        command.add_argument("target", nargs="?", help="training run path, ID, or hash")
        command.add_argument("--run", dest="run_id", help="alias for positional TARGET")
        shared.output_options(command)
    train_report = train_commands.add_parser(
        "report", help="generate or verify a selected training report module",
    )
    shared.primary_argument(train_report, "--run", "run_id", "RUN", help="training run ID, path or hash")
    train_report.add_argument("--verify", action="store_true", help="verify the selected/latest build instead of generating")
    train_report.add_argument("--build", help="derived build ID used with --verify")
    train_report.add_argument("--config", help="report module configuration including training presentation settings")
    shared.output_options(train_report)

    checkpoint = commands.add_parser("checkpoint", help="inspect local and registered checkpoints")
    checkpoint.set_defaults(handler=_checkpoint)
    checkpoint_commands = checkpoint.add_subparsers(dest="checkpoint_command", required=True)
    checkpoint_list = checkpoint_commands.add_parser("list", help="list local training checkpoints or registered resources")
    checkpoint_list.add_argument("--source", choices=("local", "registry"), default="local", help="checkpoint catalogue (default: local)")
    network = checkpoint_list.add_mutually_exclusive_group()
    network.add_argument("--offline", action="store_true", help="inspect registry and local cache without network (default)")
    network.add_argument("--online", action="store_true", help="also check registered revisions on Hugging Face")
    checkpoint_list.add_argument("--profile", help="local profile containing checkpoint path overrides (registry only)")
    shared.output_options(checkpoint_list)
    checkpoint_export = checkpoint_commands.add_parser("export", help="export a verified checkpoint bundle")
    shared.primary_argument(checkpoint_export, "--checkpoint", "checkpoint_id", "CHECKPOINT")
    checkpoint_export.add_argument("--format", choices=("bundle", "tar", "onnx"), required=True,
                                   help="bundle directory, tar archive, or ONNX (not yet implemented)")
    checkpoint_export.add_argument("--output", required=True, help="new output directory or tar file")
    shared.output_options(checkpoint_export)
    checkpoint_inspect = checkpoint_commands.add_parser("inspect", help="inspect checkpoint identity and compatibility")
    shared.primary_argument(checkpoint_inspect, "--checkpoint", "checkpoint_id", "CHECKPOINT")
    shared.output_options(checkpoint_inspect)
    checkpoint_verify = checkpoint_commands.add_parser("verify", help="verify checkpoint files and tensor structure")
    shared.primary_argument(checkpoint_verify, "--checkpoint", "checkpoint_id", "CHECKPOINT")
    shared.output_options(checkpoint_verify)


def _train(args):
    app = shared.application()
    if args.train_command == "ablate":
        deployment = None
        if args.ablate_command == "run":
            from ..training_deployment import TrainingDeployment
            deployment = TrainingDeployment(app.repository_root, environment=app.environment)
        return app.train_ablate(
            args.suite, resolve=args.ablate_command != "validate",
            output=args.output if args.ablate_command in {"materialize", "run"} else None,
            deployment=deployment,
            fit_action_normalization=args.fit_action_normalization,
        )
    if args.train_command == "profiles":
        return app.train_profiles()
    if args.train_command == "validate":
        return app.train_validate(args.profile, fit_action_normalization=args.fit_action_normalization)
    if args.train_command == "plan":
        return app.train_plan(args.profile, fit_action_normalization=args.fit_action_normalization)
    if args.train_command == "run":
        if args.dry_run:
            if args.resume_run is not None:
                raise CliUsageError("--dry-run cannot be combined with --resume-run")
            plan = app.train_plan(args.target, fit_action_normalization=args.fit_action_normalization)
            return {**plan, "side_effects_performed": False}
        from ..training_deployment import TrainingDeployment
        with shared.interruptible():
            return TrainingDeployment(shared.repository_root()).run(
                args.target, allow_dataset_download=args.allow_dataset_download,
                fit_action_normalization=args.fit_action_normalization,
                interactive_progress=sys.stderr.isatty(), report_config=args.report_config, resume_run=args.resume_run,
            )
    if args.train_command in {"status", "inspect", "verify"}:
        if args.target is not None and args.run_id is not None:
            raise CliUsageError("use TARGET or --run, not both")
        reference = args.target or args.run_id
        if reference is None:
            raise CliUsageError(f"train {args.train_command} requires a run TARGET")
        method = {"status": app.train_status, "inspect": app.train_inspect, "verify": app.train_verify}[args.train_command]
        return method(reference)
    if args.train_command == "report":
        if args.build is not None and not args.verify:
            raise CliUsageError("train report --build requires --verify")
        return app.train_report(
            args.run_id, verify=args.verify, build_id=args.build,
            config=args.config,
        )
    raise AssertionError("unhandled training command")


def _checkpoint(args):
    app = shared.application()
    if args.checkpoint_command == "list":
        if args.source == "local" and (args.online or args.offline or args.profile):
            raise CliUsageError("--online, --offline and --profile require --source registry")
        if args.source == "local":
            return app.checkpoint_list()
        return app.checkpoint_registry_list(online=args.online, profile=args.profile)
    if args.checkpoint_command == "export":
        from ..checkpoint_export import export_checkpoint
        return export_checkpoint(app._model_data_root(), args.checkpoint_id,
                                 format=args.format, output=Path(args.output))
    if args.checkpoint_command == "inspect":
        return app.checkpoint_inspect(args.checkpoint_id)
    return app.checkpoint_verify(args.checkpoint_id)

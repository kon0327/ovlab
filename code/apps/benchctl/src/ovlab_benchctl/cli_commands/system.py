"""Editor, doctor and configuration commands."""

from __future__ import annotations

import json

from . import shared


def register(commands):
    editor = commands.add_parser(
        "editor", help="open the visual workflow editor in a browser",
        description="Open Workflow Studio in the default browser. Use --serve for local planning and execution.",
    )
    editor.set_defaults(handler=_editor)
    editor.add_argument("--serve", action="store_true", help="enable live planning and supervised execution")
    editor.add_argument("--port", type=int, default=0, help="loopback port (default: automatically assigned)")
    editor.add_argument("--no-open", action="store_true", help="print the Studio URL without opening a browser")
    shared.output_options(editor)

    doctor = commands.add_parser("doctor", help="diagnose host deployment readiness without changing files")
    doctor.set_defaults(handler=_doctor)
    doctor_experiment = doctor.add_mutually_exclusive_group()
    doctor_experiment.add_argument("_pos_experiment", nargs="?", metavar="EXPERIMENT", help="also check one deployable experiment and its images")
    doctor_experiment.add_argument("--experiment", help="alias for EXPERIMENT")
    doctor.add_argument("--env-file", default="deploy/compose/.env", help="Compose environment file")
    shared.output_options(doctor)

    config = commands.add_parser("config", help="validate or resolve configuration")
    config.set_defaults(handler=_config)
    config_commands = config.add_subparsers(dest="config_command", required=True)
    validate = config_commands.add_parser("validate", help="validate a configuration")
    validate.add_argument("config")
    validate.add_argument("--mode", choices=("descriptor", "runtime"), default="descriptor")
    shared.output_options(validate)
    resolve = config_commands.add_parser("resolve", help="print deterministic resolved configuration")
    resolve.set_defaults(render="raw")
    resolve.add_argument("config")
    resolve.add_argument("--mode", choices=("descriptor", "runtime"), default="descriptor")
    resolve.add_argument("--format", choices=("yaml", "json"), default="yaml")


def _editor(args):
    if args.serve:
        from ..workflow_server import serve
        return serve(shared.repository_root(), port=args.port, open_browser=not args.no_open)
    if args.port or args.no_open:
        from ..command_protocol import CliUsageError
        raise CliUsageError("--port and --no-open require --serve")
    from ..workflow_editor import open_workflow_editor
    return open_workflow_editor(shared.repository_root())


def _doctor(args):
    from ..doctor import Doctor
    return Doctor(shared.repository_root()).run(experiment=args.experiment, env_file=args.env_file)


def _config(args):
    app = shared.application()
    if args.config_command == "validate":
        return app.validate(args.config, mode=args.mode)
    document = app.resolved_document(args.config, mode=args.mode)
    if args.format == "json":
        return json.dumps(document, sort_keys=True, separators=(",", ":"))
    from ..strict_yaml import dumps
    return dumps(document)

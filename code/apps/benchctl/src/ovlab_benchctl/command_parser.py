"""Assemble argument groups and dispatch parsed commands."""

from __future__ import annotations

import argparse
import sys

from .cli_commands import data, evaluation, extensions, playground, reporting, system, training, workflows
from .command_protocol import CommandResult


class _RootParser(argparse.ArgumentParser):
    """Normalize the shorthand report entry point."""

    def parse_args(self, args=None, namespace=None):
        arguments = list(sys.argv[1:] if args is None else args)
        if (len(arguments) > 1 and arguments[0] == "report"
                and not arguments[1].startswith("-")
                and arguments[1] not in {"auto", "generate", "publish", "verify", "profiles", "export", "recompute", "overview"}):
            arguments.insert(1, "auto")
        return super().parse_args(arguments, namespace)


def build_parser() -> argparse.ArgumentParser:
    parser = _RootParser(prog="ovlab", description="OpenVLABenchmark orchestration CLI")
    parser.add_argument(
        "-v", "--version", dest="show_version", action="store_true",
        help="show OVLAB CLI and repository revision",
    )
    parser.add_argument("--debug", action="store_true", help="include a traceback for unexpected failures")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    system.register(commands)
    playground.register(commands)
    extensions.register(commands)
    workflows.register_experiment(commands)
    evaluation.register(commands)
    reporting.register(commands)
    data.register(commands)
    training.register(commands)
    workflows.register_launchers(commands)
    # Phase-specific launchers stay compatible with workers. The evaluation
    # group is public for read-only inspection and comparison.
    commands._choices_actions = [action for action in commands._choices_actions
                                 if action.dest not in {"train", "experiment", "export", "_native-run", "_worker"}]
    return parser


def command_name(args) -> str:
    """Use the subparsers' *_command destinations in their nesting order."""
    parts = [args.command]
    parts.extend(value for name, value in vars(args).items() if name.endswith("_command"))
    if args.command == "_native-run" and args.target in {"inspect", "verify"}:
        parts.append(args.target)
    return " ".join(item for item in parts if item)


def normalize_operands(args):
    """Normalize positional aliases before invoking the selected command."""
    for name, value in vars(args).copy().items():
        if name.startswith("_pos_") and value is not None:
            setattr(args, name[len("_pos_"):], value)
    return args


def dispatch(args) -> CommandResult:
    normalize_operands(args)
    value = args.handler(args)
    return CommandResult(value, getattr(args, "json", False), getattr(args, "render", None))

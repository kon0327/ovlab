"""Common CLI argument conventions and process state."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal

from ..command_protocol import CliUsageError


@contextmanager
def configured_artifact_umask():
    """Apply a process-local artifact umask for one CLI operation."""
    raw = os.environ.get("OVLAB_ARTIFACT_UMASK")
    if raw is None:
        yield
        return
    if not isinstance(raw, str) or len(raw) not in {3, 4} or any(
        character not in "01234567" for character in raw
    ):
        raise CliUsageError("OVLAB_ARTIFACT_UMASK must be a three- or four-digit octal value")
    value = int(raw, 8)
    if value > 0o777:
        raise CliUsageError("OVLAB_ARTIFACT_UMASK must be between 0000 and 0777")
    previous = os.umask(value)
    try:
        yield
    finally:
        os.umask(previous)


def output_options(parser: argparse.ArgumentParser, *, detail: bool = True) -> None:
    """Add consistent human-detail and machine-readable output controls."""
    output = parser.add_mutually_exclusive_group()
    if detail:
        output.add_argument(
            "--detail", action="store_true",
            help="print the complete result document instead of the compact summary",
        )
    output.add_argument(
        "--json", action="store_true",
        help="print one stable machine-readable JSON envelope",
    )


def primary_argument(parser, flag, dest, metavar, *, help=None, choices=None):
    """Accept the primary operand positionally or through its established flag."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(f"_pos_{dest}", nargs="?", metavar=metavar, choices=choices, help=help)
    group.add_argument(flag, dest=dest, metavar=metavar, choices=choices, help=f"alias for {metavar}")


def repository_root() -> Path:
    return Path(os.environ.get("OVLAB_ROOT", Path(__file__).resolve().parents[6])).resolve()


def application():
    from ..application import OvlabApplication
    return OvlabApplication(repository_root())


@contextmanager
def interruptible():
    """Scope interrupt handling to a running service or workload."""
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt()

    previous = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupt)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

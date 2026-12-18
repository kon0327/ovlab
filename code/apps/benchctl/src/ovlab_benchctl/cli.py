"""Unified dependency-light OVLAB command-line interface."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import os
import sys
import traceback

from . import command_parser, command_protocol
from .cli_commands import shared
from .cli_output import write_human, write_result
from .versioning import CLI_VERSION, repository_revision


@contextmanager
def _json_diagnostics(enabled):
    """Keep plugin prints and inherited child stdout out of the CLI response."""
    if not enabled:
        yield
        return
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        try:
            os.dup2(saved, 1)
        finally:
            os.close(saved)


def main(argv=None) -> int:
    parser = command_parser.build_parser()
    args = parser.parse_args(argv)
    if args.show_version:
        value = repository_revision(shared.repository_root())
        write_human(f"ovlab {CLI_VERSION} (revision {value or 'unavailable'})")
        return command_protocol.ExitCode.SUCCESS
    if args.command is None:
        parser.print_help()
        return command_protocol.ExitCode.SUCCESS
    command = command_parser.command_name(args)
    wants_json = bool(getattr(args, "json", False))
    try:
        from .registry import registry_scope
        with (_json_diagnostics(wants_json), shared.configured_artifact_umask(),
              registry_scope(shared.repository_root(), os.environ)):
            response = command_parser.dispatch(args)
        return write_result(command, response, detail=getattr(args, "detail", False))
    except (KeyboardInterrupt, Exception) as exc:
        code = command_protocol.write_failure(command, exc, json_mode=wants_json)
        if args.debug and not isinstance(exc, KeyboardInterrupt):
            traceback.print_exc(file=sys.stderr)
        return code


if __name__ == "__main__":
    raise SystemExit(main())

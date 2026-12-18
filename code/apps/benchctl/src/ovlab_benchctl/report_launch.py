"""CLI entry point for isolated report execution."""
import os
from pathlib import Path
import sys

from .report_requests import report_request


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    root = Path(arguments.pop(0))
    try:
        # Reject unsupported flags before source acquisition, builds or mkdir.
        from .command_parser import build_parser
        build_parser().parse_args(arguments)
        request = report_request(root, arguments)
        from .execution_jobs import run_job
        print("ovlab: reporting: starting isolated worker", file=sys.stderr)
        return run_job(request, environment=dict(os.environ)).returncode
    except (OSError, ValueError, RuntimeError) as exc:
        from .command_protocol import write_failure
        return write_failure(" ".join(arguments[:2]), exc, json_mode="--json" in arguments, worker="reporting")


if __name__ == "__main__":
    raise SystemExit(main())

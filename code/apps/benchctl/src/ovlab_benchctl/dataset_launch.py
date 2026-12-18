"""Plan isolated dataset commands from the same arguments used by the host CLI."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout, suppress
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from ovlab_core.datasets import DatasetRequest

from .cli_output import compact, write_human
from .command_parser import build_parser, normalize_operands
from .command_protocol import ExitCode


_MODEL_ROOT = "/var/lib/ovlab/model-data"
_IMPORT_ROOT = "/imports/source"


def _parse(arguments):
    parser = build_parser()
    # Help belongs to the image. Let argparse distinguish help from a literal
    # operand after --, without printing a second copy of the help on the host.
    try:
        with redirect_stdout(io.StringIO()):
            args = parser.parse_args(arguments)
    except SystemExit as result:
        if result.code == 0:
            return None
        raise
    if args.command != "dataset":
        parser.error("the dataset launcher only accepts dataset commands")
    return None if args.show_version else normalize_operands(args)


def _mount(source: Path, target: str, *, writable=False):
    # Docker parses --mount as comma-separated fields, even in a single argv item.
    if any(char in str(source) for char in ',"\r\n'):
        raise ValueError(f"unsupported character in dataset bind path: {source!r}")
    mode = "" if writable else ",readonly"
    return ["--mount", f"type=bind,source={source},target={target}{mode}"]


def _publication_parents(model_root: Path, request: DatasetRequest):
    """Repair only the three shared parents. Never chmod a symlink target or version."""
    parts = ("datasets", request.source, request.name)
    path = model_root
    for part in (*parts, request.version):
        path /= part
        if path.is_symlink():
            raise ValueError("dataset publication path must not contain symbolic links")
    model_root.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(model_root, flags)
        stack.callback(os.close, parent)
        directories = []
        for part in parts:
            try:
                os.mkdir(part, mode=0o770, dir_fd=parent)
            except FileExistsError:
                pass
            parent = os.open(part, flags, dir_fd=parent)
            stack.callback(os.close, parent)
            directories.append(parent)
        for directory in directories:
            os.fchmod(directory, 0o2770)


def _import_arguments(args):
    # Serialize the validated import rather than locating a pathname by string
    # matching. Its spelling can also appear in unrelated option values.
    path = _IMPORT_ROOT if args._pos_path is not None else f"--path={_IMPORT_ROOT}"
    arguments = ["dataset", "import", path, "--name", args.name, "--version", args.version]
    if args.debug:
        arguments.insert(0, "--debug")
    if args.preparation is not None:
        arguments.append("--format=" + args.preparation)
    if args.json:
        arguments.append("--json")
    if args.detail:
        arguments.append("--detail")
    return arguments


def _bindings(model_root, args, arguments):
    if args is None or args.dataset_command in {"providers", "resolve"}:
        return [], arguments
    root = model_root / "datasets"
    if root.is_symlink():
        raise ValueError("dataset publication path must not contain symbolic links")
    operation = args.dataset_command
    if operation in {"list", "inspect", "verify", "prepare"}:
        if operation == "list" and not root.exists():
            return [], arguments
        if not root.is_dir():
            raise FileNotFoundError(f"dataset registry does not exist: {root}")
        return _mount(root, f"{_MODEL_ROOT}/datasets"), arguments
    mounts = _mount(root, f"{_MODEL_ROOT}/datasets", writable=True)
    if operation == "import":
        source = Path(args.path).expanduser()
        if not args.path or source.is_symlink() or not source.is_dir():
            raise ValueError("dataset import --path must name an existing directory without a symbolic link")
        source = source.resolve(strict=True)
        mounts.extend(_mount(source, _IMPORT_ROOT))
        request = DatasetRequest("local", args.name, args.version, local_path=source, preparation=args.preparation)
        arguments = _import_arguments(args)
    elif operation == "fetch":
        request = DatasetRequest(args.source, args.name, args.version, url=args.url, sha256=args.sha256,
                                 archive=args.archive, preparation=args.preparation, allow_local_http=args.allow_local_http)
    else:
        raise ValueError(f"unsupported dataset command: {operation}")
    _publication_parents(model_root, request)
    return mounts, arguments


def _list(command):
    """Render the image's machine-readable list with this checkout's formatter."""
    completed = subprocess.run([*command, "--json"], stdout=subprocess.PIPE)
    try:
        document = json.loads(completed.stdout)
    except ValueError:
        document = None
    if isinstance(document, dict) and document.get("status") != "success":
        errors = document.get("errors")
        for error in errors if isinstance(errors, list) else ():
            if isinstance(error, dict):
                print("ovlab:", error.get("message", "dataset list failed"), file=sys.stderr)
    if completed.returncode:
        return completed.returncode
    if (not isinstance(document, dict) or document.get("status") != "success"
            or not isinstance(document.get("result"), dict)):
        return 1
    rows = document["result"].get("datasets")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return 1
    write_human(compact("dataset list", document["result"]))
    return ExitCode.SUCCESS


def main(repository_root, arguments):
    args = _parse(arguments)
    docker = shutil.which("docker")
    if not docker:
        print("ovlab: dataset operations require Docker; the Docker CLI is unavailable.", file=sys.stderr)
        return 127
    image = os.environ.get("OVLAB_DATASET_IMAGE") or "ovlab-dataset:local"
    if image.startswith("-") or any(char.isspace() for char in image):
        print("ovlab: invalid dataset image reference", file=sys.stderr)
        return ExitCode.CONFIGURATION
    if subprocess.run([docker, "image", "inspect", image], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode:
        print(f"ovlab: dataset image is unavailable: {image}", file=sys.stderr)
        print("ovlab: build it with: bash deploy/scripts/build-images.sh dataset", file=sys.stderr)
        return ExitCode.RUNTIME
    try:
        model_root = Path(os.environ.get("OVLAB_MODEL_DATA_ROOT") or os.environ.get("OVLAB_DATA_ROOT")
                          or Path(repository_root).parent / "ovlab-data").resolve()
        mounts, arguments = _bindings(model_root, args, arguments)
    except FileNotFoundError as exc:
        print(f"ovlab: {exc}", file=sys.stderr)
        return ExitCode.POLICY_UNAVAILABLE
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ovlab: {exc}", file=sys.stderr)
        return ExitCode.CONFIGURATION
    network = "bridge" if args and args.dataset_command == "fetch" else "none"
    columns = os.environ.get("COLUMNS", "")
    if sys.stdout.isatty():
        with suppress(OSError):
            columns = str(os.get_terminal_size(sys.stdout.fileno()).columns)
    terminal = ["--env", f"COLUMNS={columns}"] if re.fullmatch(r"[1-9][0-9]*", columns) else []
    print(f"ovlab: dataset: using isolated image {image} (network={network}).", file=sys.stderr)
    command = [
        docker, "run", "--rm", "--pull=never", "--network", network, "--read-only",
        "--user", "10001:10001", "--group-add", str(os.getgid()), "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=2g,uid=10001,gid=10001,mode=0700",
        "--env", f"OVLAB_MODEL_DATA_ROOT={_MODEL_ROOT}",
        "--env", f"OVLAB_MODEL_DATA_DISPLAY_ROOT={model_root}",
        *terminal, *mounts, image, *arguments,
    ]
    if args and args.dataset_command == "list" and not args.json and not args.detail:
        return _list(command)
    os.execv(docker, command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))

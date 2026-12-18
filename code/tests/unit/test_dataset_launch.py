"""Public dataset command adapter, exercised against a local recording Docker stub."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ovlab_benchctl.command_parser import build_parser, normalize_operands


ROOT = Path(__file__).resolve().parents[3]
IMAGE = "fixture/dataset:local"
TARGET = "/var/lib/ovlab/model-data/datasets"


@pytest.fixture
def launch(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
if [ "$1" = image ]; then
    exit "${INSPECT_STATUS:-0}"
fi
printf '%s\\0' "$@" > "$LOG"
printf '%s' "${IMAGE_OUTPUT:-}"
exit "${IMAGE_STATUS:-0}"
""")
    docker.chmod(0o755)
    shim = tmp_path / "python"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n')
    shim.chmod(0o755)
    log = tmp_path / "arguments"
    data = tmp_path / "model data"

    def run(*arguments, **overrides):
        log.unlink(missing_ok=True)
        environment = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
                           OVLAB_PYTHON=str(shim), OVLAB_DATASET_IMAGE=IMAGE,
                           OVLAB_DATASET_RUNTIME="docker", OVLAB_MODEL_DATA_ROOT=str(data), LOG=str(log))
        result = subprocess.run([str(ROOT / "ovlab"), *arguments], cwd=tmp_path, env={**environment, **overrides},
                                text=True, capture_output=True)
        recorded = log.read_text().split("\0")[:-1] if log.exists() else []
        return result, recorded

    return run, data


def mounts(command):
    return [command[index + 1] for index, value in enumerate(command) if value == "--mount"]


@pytest.mark.parametrize("arguments", [
    ["input", "--version", "1", "--name", "input"],
    ["--name=input", "--version=1", "--path=input", "--format=input", "--json"],
    ["--name=input", "--path=not-the-selected-source", "--path", "input", "--detail", "--version=1"],
    ["--version=1", "--name", "input", "--format=-example", "--", "input"],
])
def test_import_rewrites_only_the_parsed_path_and_preserves_flags(tmp_path, launch, arguments):
    run, data = launch
    source = tmp_path / "input"
    source.mkdir()
    host = ["--debug", "dataset", "import", *arguments]
    result, command = run(*host)
    assert result.returncode == 0, result.stderr
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--user") + 1] == "10001:10001"
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert {"--pull=never", "--read-only", "no-new-privileges:true"} <= set(command)
    assert mounts(command) == [
        f"type=bind,source={data}/datasets,target={TARGET}",
        f"type=bind,source={source},target=/imports/source,readonly",
    ]
    assert (data / "datasets/local/input").stat().st_mode & 0o7777 == 0o2770
    parser = build_parser()
    requested = normalize_operands(parser.parse_args(host))
    forwarded = normalize_operands(parser.parse_args(command[command.index(IMAGE) + 1:]))
    assert forwarded.path == "/imports/source"
    assert requested.path == "input"
    for field in ("version", "name", "debug", "json", "detail", "preparation"):
        assert getattr(forwarded, field) == getattr(requested, field)


@pytest.mark.parametrize("args", [
    ("fetch", "--source=libero", "--name=libero_10"),
    ("fetch", "--name=libero_10", "--source", "libero", "--archive=zip", "--json"),
    ("fetch", "--source", "libero", "--", "libero_10"),
])
def test_explicit_fetch_only_enables_bridge_for_the_validated_dataset(launch, args):
    run, data = launch
    result, command = run("--debug", "dataset", *args)
    assert result.returncode == 0, result.stderr
    assert command[command.index("--network") + 1] == "bridge"
    assert mounts(command) == [f"type=bind,source={data}/datasets,target={TARGET}"]
    assert (data / "datasets/libero/libero_10").is_dir()


@pytest.mark.parametrize(("args", "registry"), [
    (("fetch", "--source", "libero", "-h"), False),
    (("resolve", "suite", "--benchmark", "libero"), False),
    (("providers",), False),
    (("inspect", "id"), True),
    (("prepare", "id", "--format", "rlds"), True),
    (("verify", "--dataset=id"), True),
    (("list", "--detail"), True),
])
def test_read_operations_never_receive_network_or_writable_storage(launch, args, registry):
    run, data = launch
    root = data / "datasets"
    root.mkdir(parents=True)
    root.chmod(0o750)
    result, command = run("dataset", *args)
    assert result.returncode == 0, result.stderr
    assert command[command.index("--network") + 1] == "none"
    expected = [f"type=bind,source={root},target={TARGET},readonly"] if registry else []
    assert mounts(command) == expected
    assert root.stat().st_mode & 0o7777 == 0o750
    assert command[command.index(IMAGE) + 1:] == ["dataset", *args]


@pytest.mark.parametrize(("args", "code"), [
    (("fetch", "--name", "test"), 2),
    (("fetch", "first", "--name=second", "--source=test"), 2),
    (("import", "a", "--path=b", "--name=test", "--version=1"), 2),
    (("fetch", "--name=valid", "--source=../other"), 3),
    (("fetch", "valid", "--source=test", "--version=.."), 3),
    (("fetch", "valid", "--source=test", "--sha256=invalid"), 3),
    (("import", "--path=", "--name=test", "--version=1"), 3),
    (("import", "missing", "--name=test", "--version=1"), 3),
    (("verify", "missing"), 4),
])
def test_invalid_arguments_never_create_publication_roots(launch, args, code):
    run, data = launch
    result, command = run("dataset", *args)
    assert result.returncode == code, result.stderr
    assert not command and not data.exists()


@pytest.mark.parametrize("component", ["datasets", "datasets/provider", "datasets/provider/name",
                                       "datasets/provider/name/1"])
def test_no_symlink_traversal_or_permission_changes_on_rejection(tmp_path, launch, component):
    run, data = launch
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    path = data / component
    path.parent.mkdir(parents=True, mode=0o700)
    path.symlink_to(other, target_is_directory=True)
    result, command = run("dataset", "fetch", "name", "--source=provider")
    assert result.returncode == 3 and not command
    assert not list(other.iterdir())
    assert (other.stat().st_mode & 0o7777) == (path.parent.stat().st_mode & 0o7777) == 0o700


@pytest.mark.parametrize("malformed", ["source-link", "input,readonly=false", 'unsafe"name'])
def test_import_cannot_redirect_a_mount_or_inject_docker_fields(tmp_path, launch, malformed):
    run, data = launch
    source = tmp_path / malformed
    if malformed == "source-link":
        source.symlink_to(tmp_path, target_is_directory=True)
    else:
        source.mkdir()
    result, command = run("dataset", "import", malformed, "--name=valid", "--version=1")
    assert result.returncode == 3 and not command and not data.exists()


@pytest.mark.parametrize(("environment", "status"), [
    ({"INSPECT_STATUS": "1"}, 6),
    ({"OVLAB_DATASET_IMAGE": "--privileged"}, 3),
])
def test_unavailable_or_invalid_image_cannot_prepare_storage(launch, environment, status):
    run, data = launch
    result, command = run("dataset", "fetch", "test", "--source=provider", **environment)
    assert result.returncode == status and not command and not data.exists()


@pytest.mark.parametrize(("payload", "status", "expected"), [
    ('{"status":"error","errors":[{"message":"registry problem"}]}', "0", 1),
    ('{"status":"error","errors":[{"message":"registry problem"}]}', "7", 7),
    ('{"status":"success","result":{"datasets":[1]}}', "0", 1),
    ("not JSON", "0", 1),
    ("not JSON", "6", 6),
])
def test_list_does_not_leak_worker_json_or_mask_process_failures(launch, payload, status, expected):
    run, data = launch
    result, command = run("dataset", "list", IMAGE_OUTPUT=payload, IMAGE_STATUS=status)
    assert result.returncode == expected and not result.stdout
    assert command[-3:] == ["dataset", "list", "--json"] and not mounts(command)
    if "registry problem" in payload:
        assert "registry problem" in result.stderr
    assert not data.exists()

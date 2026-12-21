"""Run pytest in a disposable copy. The no-argument gate needs no model cache."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
CPU_TESTS = (
    "code/tests/unit/test_architecture.py",
    "code/tests/unit/test_loopback.py",
    "code/tests/unit/playground/test_session.py",
    "code/tests/unit/config/test_document_validation.py",
    "code/tests/unit/test_registry_scope.py",
    "code/tests/unit/test_dataset_launch.py",
    "code/tests/workflow_builder/test_catalog.py",
    "code/tests/unit/module_sdks/test_sdk_imports.py",
    "code/tests/unit/test_extension_updates.py",
    "code/tests/unit/test_source_checks.py",
    "code/tests/unit/test_rollout_offline.py",
    "code/tests/unit/test_sif_staging.py",
    "code/tests/unit/test_module_artifacts.py",
    "code/tests/unit/test_pytest_workspace.py",
    "code/tests/integration/test_rollout_recovery.py",
    "code/tests/integration/test_extension_isolation.py",
    "code/tests/integration/test_extension_project_gate.py",
    "code/tests/integration/test_module_extension_examples.py",
    "code/tests/integration/test_cpu_extension_examples.py",
    "code/tests/integration/test_registered_git_extension.py",
)
CPU_REGISTRY = Path("examples/benchmark-plugin/registry.json")


def copy_checkout(source, destination, env):
    """Include current edits, but never synchronize ignored data or personal profiles."""
    trees = {".github", "code", "config", "deploy", "docs", "examples", "modules", "references"}
    single = {"configs/README.md", "experiments/README.md", "plugins/registry.json", "VERSION",
              "ovlab", "pytest.ini", ".dockerignore", ".gitignore"}
    if (source / ".git").exists():
        data = subprocess.check_output(
            ["git", "-C", source, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], env=env)
        candidates = (source / os.fsdecode(name) for name in data.split(b"\0") if name)
    else:
        # git archive and source distributions have no Git index.
        ignored = {".git", ".cache", "__pycache__", ".pytest_cache", "build", "dist", ".venv",
                   ".generated", "snapshots", ".archive", "compound-peft"}
        def files():
            yield from (source / name for name in single)
            yield from (path for path in source.iterdir() if path.name not in single)
            for tree in trees:
                if (source / tree).is_symlink():
                    continue
                for directory, subdirs, names in os.walk(source / tree):
                    subdirs[:] = [name for name in subdirs if name not in ignored and not name.endswith(".egg-info")]
                    yield from (Path(directory) / name for name in names)
        candidates = files()
    for path in candidates:
        relative = path.relative_to(source)
        if relative.parts[0] not in trees and str(relative) not in single and not (
                len(relative.parts) == 1 and (path.suffix == ".md" or path.name.startswith("install-ovlab"))):
            continue
        if ((path.name.startswith(".env") and path.name != ".env.example")
                or path.name == "images.local.env" or path.name.startswith(".ovlab-")):
            continue
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)


def test_environment(home):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("OVLAB_", "PYTHON", "PYTEST_", "GIT_", "XDG_", "SLURM_"))}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", GIT_OPTIONAL_LOCKS="0",
               OVLAB_PYTHON=sys.executable, OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "1"),
               HOME=str(home), TMPDIR=str(home))
    # Browser tests can use an existing installation without using the caller's profile.
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ms-playwright"
    if cache.is_dir():
        env.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    return env


def main(arguments):
    # Keep selectors and node IDs relative to the private copy, including absolute CLI paths.
    args = [arg.removeprefix(str(ROOT) + "/") for arg in arguments]
    selected = [Path(arg.split("::", 1)[0]) for arg in args if not arg.startswith("-")
                and (ROOT / arg.split("::", 1)[0]).exists()]
    if not selected:
        args = [*CPU_TESTS, *args]
        selected = list(map(Path, CPU_TESTS))
    cpu = all(str(path) in CPU_TESTS for path in selected)
    quic = any(path.is_relative_to(suite) or suite.is_relative_to(path) for path in selected
               for suite in (Path("code/tests/unit/quic_method"), Path("code/tests/manual/policies/openvla_quic")))
    with tempfile.TemporaryDirectory(prefix="ovlab-pytest-") as directory:
        root = Path(directory) / "checkout"
        env = test_environment(Path(directory))
        if cpu:
            env.update(GIT_ALLOW_PROTOCOL="file", PIP_NO_INDEX="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        copy_checkout(ROOT, root, env)
        sources = [*sorted(root.glob("code/packages/*/src")), *sorted(root.glob("code/apps/*/src")),
                   *sorted(root.glob("modules/*/src")), root / "code/tests"]
        env["PYTHONPATH"] = os.pathsep.join(map(str, sources))
        command = [sys.executable, "deploy/scripts/test-extension-paths.py", "--stage-from", str(ROOT)]
        explicit = os.environ.get("OVLAB_EXTENSION_REGISTRY") if arguments else None
        if explicit:
            path = (ROOT / Path(explicit).expanduser()).resolve()
            if path.is_relative_to(ROOT) and (root / path.relative_to(ROOT)).is_file():
                path = root / path.relative_to(ROOT)
            else:
                command.extend(["--registry-from", str(path)])
                path = root / "configs/.pytest-registry.json"
            env["OVLAB_EXTENSION_REGISTRY"] = str(path)
        elif cpu or (not (ROOT / "plugins/.cache/extensions").is_dir() and not quic):
            env["OVLAB_EXTENSION_REGISTRY"] = str(root / CPU_REGISTRY)

        if quic:
            command.append("--quic")
        paths = subprocess.run(command, cwd=root, env=env, text=True, stdout=subprocess.PIPE)
        if paths.returncode:
            return paths.returncode
        if paths.stdout.strip():
            env["PYTHONPATH"] += os.pathsep + paths.stdout.strip()
        if (root / "external/openvla-quic").is_dir():
            args = ["-p", "helpers.quic_source_guard", *args]
        return subprocess.call([sys.executable, "-m", "pytest", *args], cwd=root, env=env)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Check production dependency directions, including imports inside hooks."""
import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import sys

from packaging.requirements import Requirement

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[3]
SOURCES = tuple(p for tree in ("code/apps", "code/packages", "modules")
                for p in (ROOT / tree).glob("*/src"))


def _imports(path, module, known):
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                child = f"{base}.{alias.name}"
                yield child if child in known else base


def test_dependency_directions_and_cycles():
    files = {}
    owners = {}
    declared = {}
    for folder in SOURCES:
        with (folder.parent / "pyproject.toml").open("rb") as stream:
            metadata = tomllib.load(stream)["project"]
        project = metadata["name"]
        dependencies = list(metadata.get("dependencies", ()))
        for extra in metadata.get("optional-dependencies", {}).values():
            dependencies.extend(extra)
        declared[project] = {Requirement(item).name for item in dependencies}
        for path in folder.rglob("*.py"):
            name = ".".join(path.relative_to(folder).with_suffix("").parts).removesuffix(".__init__")
            assert name not in files, f"duplicate import {name} in {folder}"
            files[name] = path
            package = name.partition(".")[0]
            assert owners.setdefault(package, project) == project, f"split namespace {package}"
    modules, packages = TopologicalSorter(), TopologicalSorter()
    providers = {name.split(".")[0] for name, path in files.items() if ROOT / "modules" in path.parents}
    for name, path in files.items():
        owner = name.partition(".")[0]
        for target in _imports(path, name, files):
            dependency = target.partition(".")[0]
            edge = f"{name} imports {target}"
            if dependency in owners and owners[owner] != owners[dependency]:
                assert owners[dependency] in declared[owners[owner]], f"undeclared dependency: {edge}"
            if owner == "ovlab_config":
                assert dependency == owner or dependency in sys.stdlib_module_names, edge
            if owner not in providers:
                assert dependency not in providers, edge
                assert not dependency.startswith(("ovlab_openvla", "ovlab_libero", "quic_petf",
                                                  "openvla", "libero", "prismatic")), edge
            if owner.endswith("_sdk") or owner in {"ovlab_core", "ovlab_benchmarks"}:
                assert dependency not in {"ovlab_runner", "ovlab_benchctl"}, edge
            if owner == "ovlab_runner":
                assert dependency != "ovlab_benchctl", edge
            if owner == "ovlab_reports_standard" and dependency == "ovlab_runner":
                assert target == "ovlab_runner.evidence", edge
            if owner == "ovlab_benchctl" and name != "ovlab_benchctl.cli":
                assert target != "ovlab_benchctl.cli", edge
            if target in files and target != name:
                modules.add(name, target)
                if owner != dependency:
                    packages.add(owner, dependency)
    # CycleError reports the concrete chain, including nested/local imports.
    modules.prepare()
    packages.prepare()


def test_cli_and_evaluation_control_load_without_site_packages():
    paths = [str(path) for path in SOURCES if ROOT / "modules" not in path.parents]
    script = f"""import sys
sys.path[:0] = {paths!r}
from ovlab_benchctl import cli, command_parser, deployment, extensions
command_parser.build_parser()
assert not any(name.startswith(("torch", "ovlab_openvla", "ovlab_libero")) for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script], check=True)

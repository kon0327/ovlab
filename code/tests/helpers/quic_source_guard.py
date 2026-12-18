"""Fail before computation if an editable or installed package wins import resolution."""
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
PACKAGES = {
    "quic_petf": ROOT / "external/openvla-quic/quic_petf",
    "quic_petf_vla": ROOT / "external/quic-peft-vla/src/quic_petf_vla",
}


def verify_spec(name, spec, package):
    origin = getattr(spec, "origin", None)
    if not origin or not Path(origin).resolve().is_relative_to(package) or (
            name in PACKAGES and Path(origin).resolve() != package / "__init__.py"):
        raise pytest.UsageError(f"unexpected {name} import {origin}, expected {package}")


class QuicImports:
    """Check lazy imports before executing a module, even if sys.path changes."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        package = PACKAGES.get(fullname.partition(".")[0])
        if package is None:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            raise ModuleNotFoundError(fullname, name=fullname)
        verify_spec(fullname, spec, package)
        return spec


def check_imports():
    for name, module in tuple(sys.modules.items()):
        package = PACKAGES.get(name.partition(".")[0])
        if package and module is not None:
            path = getattr(module, "__file__", None)
            if not path or not Path(path).resolve().is_relative_to(package):
                raise pytest.UsageError(f"unexpected {name} module {path}, expected {package}")
    for name, package in PACKAGES.items():
        verify_spec(name, find_spec(name), package)


def pytest_sessionstart(session):
    check_imports()
    sys.meta_path.insert(0, QuicImports)


def pytest_collection_finish(session):
    check_imports()

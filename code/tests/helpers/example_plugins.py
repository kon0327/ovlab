"""Isolate imports from temporary CPU example checkouts across pytest cases."""
from contextlib import contextmanager
import sys


@contextmanager
def isolated_example_plugins():
    names = {"example_policy", "example_benchmark", "fixture_support"}

    def loaded():
        return {key: value for key, value in sys.modules.copy().items() if key.partition(".")[0] in names}

    previous = loaded()
    try:
        for key in previous:
            del sys.modules[key]
        yield
    finally:
        for key in loaded():
            del sys.modules[key]
        sys.modules.update(previous)

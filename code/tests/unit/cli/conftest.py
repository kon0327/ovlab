"""Materialize CLI configuration fixtures in the private test checkout."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil

import pytest

from helpers.evaluation_fixtures import write_evaluation_fixtures


@contextmanager
def cli_configurations(root):
    # test.sh gives each session its own tree. Serialize direct pytest invocations
    # sharing a checkout so a failed mkdir can never remove another session's data.
    configs = root / "configs"
    directory = os.open(configs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        destination = configs / ".tests"
        if destination.exists() or destination.is_symlink():
            raise RuntimeError(f"test configuration destination already exists: {destination}")
        try:
            yield write_evaluation_fixtures(root, destination)
        finally:
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
    finally:
        os.close(directory)


@pytest.fixture(scope="session", autouse=True)
def evaluation_configurations():
    with cli_configurations(Path(__file__).resolve().parents[4]) as configurations:
        yield configurations

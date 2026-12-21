"""Stop only local Playground processes that still hold their original marker."""
import os
import subprocess
import sys

from ovlab_benchctl.playground_runtime import _directory, playground_deployment, stop


def test_stop_multiple_sessions_and_ignore_reused_pid(tmp_path):
    owner = playground_deployment(tmp_path)
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    child = """
import signal, sys
from pathlib import Path
from ovlab_benchctl.playground_runtime import playground_deployment, running
with running(playground_deployment(Path(sys.argv[1]))):
    print("ready", flush=True)
    try:
        signal.pause()
    except KeyboardInterrupt:
        pass
"""
    children = []
    try:
        for _ in range(2):
            process = subprocess.Popen([sys.executable, "-c", child, str(tmp_path)],
                                       env=environment, text=True, stdout=subprocess.PIPE)
            children.append(process)
            assert process.stdout.readline().strip() == "ready"
        stale = _directory(owner) / f"{os.getpid()}-stale"
        stale.write_text("0")
        assert stop(owner, timeout=5) == {"sessions": 2, "models": []}
        assert all(child.wait(timeout=5) == 0 for child in children)
        assert stop(owner)["sessions"] == 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)

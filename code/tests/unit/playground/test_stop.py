"""Stop only local Playground processes that still hold their original marker."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from ovlab_benchctl.playground_models import PlaygroundModels
from ovlab_benchctl.playground_runtime import _directory, playground_deployment, stop


def test_interrupted_startup_returns_success_and_restores_signals(monkeypatch, tmp_path, capsys):
    from ovlab_benchctl.cli import main
    from ovlab_benchctl.cli_commands import playground

    def interrupt(args, root, models):
        signal.raise_signal(signal.SIGINT)

    previous = signal.getsignal(signal.SIGINT)
    monkeypatch.setenv("OVLAB_MODEL_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(playground, "_serve", interrupt)
    assert main(["playground"]) == 0
    assert signal.getsignal(signal.SIGINT) == previous
    output = capsys.readouterr()
    assert output.out.endswith("Playground stopped.\n") and "operation interrupted" not in output.err


def test_shutdown_interrupts_only_the_current_build(tmp_path):
    models = PlaygroundModels(tmp_path, {})
    marker = tmp_path / "build"
    command = ["bash", "-c", 'echo $$ > "$1" && exec sleep 30', "build-test", str(marker)]
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(models._run, command, timeout=12, check=False)
        try:
            for _ in range(100):
                if marker.exists() and marker.read_text().strip():
                    break
                time.sleep(.02)
            pid = int(marker.read_text())
            assert os.getpgid(pid) == pid
        finally:
            models.closing = True
        with pytest.raises(RuntimeError, match="Playground is closing"):
            future.result(timeout=8)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_stop_counts_model_cleaned_up_by_its_session(tmp_path, monkeypatch):
    from ovlab_benchctl import playground_runtime

    owner = playground_deployment(tmp_path, environment={"OVLAB_DATA_ROOT": str(tmp_path)})
    record = owner.state_root / "demo" / "deployment.json"
    record.parent.mkdir(parents=True)
    instance = dict(managed_by=owner.managed_by, container_id="example")
    record.write_text(json.dumps(dict(instance, status="ready")))
    marker = _directory(owner) / "123-test"
    marker.touch()

    def interrupt(path, pid):
        record.write_text(json.dumps(dict(instance, status="stopped")))
        path.unlink()
        return True

    monkeypatch.setattr(playground_runtime, "_interrupt", interrupt)
    assert stop(owner) == {"sessions": 1, "models": ["demo"]}
    assert stop(owner) == {"sessions": 0, "models": []}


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

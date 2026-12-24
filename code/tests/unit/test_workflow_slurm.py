"""Local scheduler doubles, real Unix signals and durable recovery state."""
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import pytest

from ovlab_benchctl import workflow_slurm as slurm
from ovlab_benchctl.cli_commands.workflows import workflow_environment
from ovlab_benchctl.command_parser import build_parser
from ovlab_benchctl.command_protocol import CliUsageError
from ovlab_benchctl.training_pause import forward_pause, PAUSE_TOKEN, pause_probe
from ovlab_policy_sdk.training_resume import TrainingPaused, TrainingRecovery

ROOT = Path(__file__).resolve().parents[3]
SPEC = "examples/experiments/mock-smoke.yaml"


def options(*extra):
    return build_parser().parse_args(["slurm", "submit", SPEC, "--time", "02:00:00", "--max-segments", "3", *extra])


@pytest.fixture
def chain(tmp_path, monkeypatch):
    commands = []
    jobs = {}

    def scheduler(command, script=None):
        commands.append(command)
        if command[0] == "sbatch":
            job = str(100 + len(jobs))
            parts = shlex.split(script.splitlines()[1])
            assert parts[:4] == ["exec", str(ROOT / "ovlab"), "slurm", "segment"]
            jobs[job] = Path(parts[4]), int(parts[5]), parts[6]
            return job + ";local"

    monkeypatch.setattr(slurm, "_scheduler", scheduler)
    env = dict(os.environ, OVLAB_DATA_ROOT=str(tmp_path), OVLAB_RUNS_ROOT=str(tmp_path / "runs"))
    for name in slurm._PLACEMENT:
        env.pop(name, None)
    slurm.submit(ROOT, options(), env)

    def start(job):
        monkeypatch.setenv("SLURM_JOB_ID", job)
        return slurm.segment(ROOT, *jobs[job])

    return start, commands, jobs["100"][0]


def test_dry_run_no_submission_and_placement(tmp_path):
    args = options("--rollout-workers", "2", "--gpu-pool", "0,1", "--gpus", "2", "--dry-run")
    env = dict(workflow_environment(args), OVLAB_RUNS_ROOT=str(tmp_path))
    result = slurm.submit(ROOT, args, env)
    assert "--signal=B:USR1@600" in result["command"] and "--gres=gpu:2" in result["command"]
    assert result["config"]["environment"]["OVLAB_ROLLOUT_WORKERS"] == "2"
    assert not list(tmp_path.iterdir())
    for bad in (["--rollout-workers", "65"], ["--gpu-pool", "0,00"], ["--rollout-block-size", "-1"]):
        with pytest.raises(CliUsageError):
            workflow_environment(options(*bad))
    with pytest.raises(slurm.ExperimentSpecError):
        slurm.submit(ROOT, options("--warning-seconds", "9000"), env)


def test_training_must_fit_slurm_pool_before_submission(monkeypatch, tmp_path):
    from ovlab_benchctl import training_plugins

    def node(path, count):
        return {"path": path, "configuration": {"train": {"document": {"resources": {"gpu_count": count}}}}}

    steps = [{"node": key, "phase": "train"} for key in ("first", "child/train")]
    plan = {"spec": SPEC, "steps": steps, "nodes": [node(step["node"], 2) for step in steps]}
    monkeypatch.setattr(slurm.ExperimentWorkflow, "plan", lambda *_: plan)
    monkeypatch.setattr(training_plugins, "training_image", lambda *_: {"gpu": True})
    monkeypatch.setattr(slurm, "_scheduler", lambda *_: pytest.fail("unexpected sbatch"))
    env = {"OVLAB_RUNS_ROOT": str(tmp_path)}
    for allocation, pool in ((1, {}), (2, {"OVLAB_GPU_POOL": "0"}), (2, {"OVLAB_GPU_DEVICE": "1"})):
        with pytest.raises(slurm.ExperimentSpecError, match="requires 2 GPUs"):
            slurm.submit(ROOT, options("--gpus", str(allocation)), {**env, **pool})
    with pytest.raises(slurm.ExperimentSpecError, match="GPU pool exceeds"):
        slurm.submit(ROOT, options("--gpus", "2"), {**env, "OVLAB_GPU_POOL": "1,2"})
    assert not list(tmp_path.iterdir())
    # Independent phases can share one allocation through the lease manager.
    slurm.submit(ROOT, options("--gpus", "2", "--dry-run"), {**env, "OVLAB_GPU_POOL": "1,0"})
    # Completed training may need reporting only. A CPU phase has no GPU requirement.
    resumed = {**plan, "pending_steps": steps, "verified_steps": steps, "source_plan_sha256": "a" * 64}
    monkeypatch.setattr(slurm.ExperimentWorkflow, "resume", lambda *a, **k: resumed)
    slurm.submit(ROOT, options("--gpus", "0", "--resume", "--dry-run"), env)
    monkeypatch.setattr(training_plugins, "training_image", lambda *_: {"gpu": False})
    slurm.submit(ROOT, options("--gpus", "0", "--dry-run"), env)


@pytest.mark.parametrize("signum", [signal.SIGUSR1, signal.SIGTERM])
def test_prequeue_resume_cancel(chain, signum, monkeypatch):
    start, calls, directory = chain
    previous = signal.getsignal(signum)

    def train(self, spec, **kwargs):
        assert calls[-1][-1] == "--dependency=afterany:100"
        self.on_created("original")
        os.kill(os.getpid(), signum)
        assert self.pause_signal == signum.name
        raise KeyboardInterrupt

    def resume(self, instance, **kwargs):
        assert instance == "original" and self.environment["CUDA_VISIBLE_DEVICES"] == "5"
        assert calls[-1][-1] == "--dependency=afterany:101"

    monkeypatch.setattr(slurm.ExperimentWorkflow, "run", train)
    monkeypatch.setattr(slurm.ExperimentWorkflow, "resume", resume)
    with pytest.raises(slurm.WorkflowPaused):
        start("100")
    assert signal.getsignal(signum) == previous
    with pytest.raises(slurm.ExperimentExecutionError, match="unexpected"):
        start("100")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    assert start("101")["status"] == "completed"
    assert calls[-1] == ["scancel", "102"]
    assert start("102")["skipped"]
    events = [json.loads(line) for line in (directory / "segments.jsonl").read_text().splitlines()]
    assert [row["reason"] for row in events if row["event"] == "finish"] == [signum.name, "success"]


def test_abrupt_exit_after_submission(chain, monkeypatch):
    start, _, directory = chain

    def crash(self, spec, **kwargs):
        self.on_created("interrupted")
        os._exit(17)

    monkeypatch.setattr(slurm.ExperimentWorkflow, "run", crash)
    child = os.fork()
    if child == 0:
        try:
            start("100")
        finally:
            os._exit(18)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 17
    recovered = []
    monkeypatch.setattr(slurm.ExperimentWorkflow, "resume", lambda self, ref, **kwargs: recovered.append(ref))
    # The scheduler double in the parent has no shared memory with the dead child.
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    digest = slurm._spec_hash(json.loads((directory / "chain.json").read_text()))
    assert slurm.segment(ROOT, directory, 2, digest)["status"] == "completed"
    assert recovered == ["interrupted"]
    assert '"event":"recovery"' in (directory / "segments.jsonl").read_text()


def test_stop_before_dispatch(chain):
    start, calls, directory = chain
    (directory / "STOP").touch()
    assert start("100")["status"] == "stopped"
    assert len(calls) == 1


def test_terminal_error_cancels_only_own_successor(chain, monkeypatch):
    start, calls, directory = chain
    monkeypatch.setattr(slurm.ExperimentWorkflow, "plan", lambda *a, **k: {"changed": True})
    with pytest.raises(slurm.ExperimentIntegrityError, match="changed"):
        start("100")
    assert calls[-1] == ["scancel", "101"]
    assert json.loads((directory / "state.json").read_text())["status"] == "failed"


def test_exhaustion_and_no_fourth_job(chain, monkeypatch):
    start, calls, directory = chain

    def pause(*args, **kwargs):
        raise TrainingPaused("saved")

    monkeypatch.setattr(slurm.ExperimentWorkflow, "run", pause)
    for job in ("100", "101", "102"):
        with pytest.raises(slurm.WorkflowPaused):
            start(job)
    assert len(calls) == 3
    assert json.loads((directory / "state.json").read_text())["status"] == "exhausted"


@pytest.mark.parametrize("signum", [signal.SIGUSR1, signal.SIGTERM])
def test_pause_across_pid_boundary(tmp_path, monkeypatch, signum):
    token = "b" * 32
    monkeypatch.setenv(PAUSE_TOKEN, token)
    (tmp_path / "metrics.jsonl").write_text("{}\n")
    with forward_pause(tmp_path, token):
        subprocess.run([sys.executable, "-c", f"import os; os.kill({os.getpid()}, {int(signum)})"],
                       check=True, start_new_session=True)
        recovery = TrainingRecovery(tmp_path, {}, every_steps=10, should_stop=pause_probe(tmp_path))
        with pytest.raises(TrainingPaused, match="step 1"):
            recovery.checkpoint(1, lambda path: path.write_bytes(b"state"))
        assert recovery.point.path.read_bytes() == b"state"
        monkeypatch.setenv(PAUSE_TOKEN, "a" * 32)
        assert not pause_probe(tmp_path)()
    assert not list((tmp_path / "recovery").glob(".pause-*"))


def test_batch_warning_reaches_isolated_training_process(tmp_path, monkeypatch):
    """Actual scheduler loop -> CLI process in a new session -> durable pause."""
    root = tmp_path / "checkout"
    root.mkdir()
    launcher = root / "ovlab"
    launcher.write_text(f"""#!{sys.executable}
import json, os, signal, time
from pathlib import Path
from ovlab_benchctl.training_pause import forward_pause, PAUSE_TOKEN, pause_probe
from ovlab_policy_sdk.training_resume import TrainingPaused, TrainingRecovery
root = Path(os.environ["OVLAB_RUNS_ROOT"])
os.environ[PAUSE_TOKEN] = "d" * 32
with forward_pause(root, os.environ[PAUSE_TOKEN]):
    (root / "metrics.jsonl").touch()
    recovery = TrainingRecovery(root, {{}}, every_steps=1000, should_stop=pause_probe(root))
    os.kill(os.getppid(), signal.SIGUSR1)
    for step in range(1, 200):
        time.sleep(0.025)
        try:
            recovery.checkpoint(step, lambda path: path.write_bytes(b"saved"))
        except TrainingPaused:
            print(json.dumps({{"status":"error","errors":[{{"code":"training_paused","message":"saved"}}]}}))
            raise SystemExit(75)
raise SystemExit(1)
""")
    launcher.chmod(0o700)
    workflow = slurm.ExperimentWorkflow(root)
    monkeypatch.setattr(workflow, "_publish_overview", lambda *args: None)
    monkeypatch.setattr(workflow, "_materialize", lambda *args: "train.yaml")
    node = {"path": "", "execute": ["train"], "depends_on": [], "configuration": {"train": {"document": {}}}}
    plan = {"nodes": [node], "selected_nodes": [""], "steps": [{"node": "", "phase": "train"}],
            "execution": {"max_workers": 1}, "reporting": {"config": "report"}}
    result = {"nodes": {}, "experiment_id": "relay"}
    with slurm._signals(workflow), pytest.raises(KeyboardInterrupt):
        workflow._execute_steps(plan, result, tmp_path, tmp_path, tmp_path, tmp_path)
    assert result["failures"][0]["type"] == "TrainingPaused"
    assert next((tmp_path / "recovery").glob("step-*.state")).read_bytes() == b"saved"


def test_real_cli_executes_generated_script_locally(tmp_path):
    """Run the actual launcher with only fake sbatch/scancel on PATH for scheduling."""
    from helpers.slurm import scheduler_commands
    commands = scheduler_commands(tmp_path)
    env = dict(os.environ, PATH=str(commands) + os.pathsep + os.environ["PATH"], FAKE_DIR=str(commands),
               OVLAB_ROOT=str(ROOT), OVLAB_PYTHON=sys.executable, OVLAB_RUNS_ROOT=str(tmp_path / "with spaces"),
               OVLAB_DATA_ROOT=str(tmp_path), OVLAB_REPORTING_RUNTIME="host")
    env.pop("SLURM_JOB_ID", None)
    submit = subprocess.run([str(ROOT / "ovlab"), "slurm", "submit", SPEC, "--max-segments", "2",
                             "--time", "01:00:00", "--gpus", "0", "--json"], cwd=ROOT, env=env,
                            check=True, text=True, capture_output=True, timeout=60)
    chain = Path(json.loads(submit.stdout)["result"]["directory"])
    (chain / "STOP").touch()
    executed = subprocess.run(["bash", str(commands / "401")], cwd=ROOT, env=dict(env, SLURM_JOB_ID="401"),
                              check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(executed.stdout)["result"]["status"] == "stopped"
    assert len((commands / "log").read_text().splitlines()) == 1
    assert (chain / "lock").read_text().strip() == "401"


def test_concurrent_launch_rejected_and_snapshot_checked(chain):
    start, calls, directory = chain
    with slurm._lock(directory, "100"):
        with pytest.raises(slurm.ExperimentExecutionError, match="another Slurm segment"):
            start("100")
    assert len(calls) == 1
    with pytest.raises(slurm.ExperimentIntegrityError):
        slurm.segment(ROOT, directory, 1, "0" * 64)


def test_failed_prequeue_never_runs_workload(chain, monkeypatch):
    start, _, directory = chain
    monkeypatch.setattr(slurm, "_scheduler", lambda *args: "unparseable")
    monkeypatch.setattr(slurm.ExperimentWorkflow, "run", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(slurm.ExperimentExecutionError, match="invalid job ID"):
        start("100")
    assert json.loads((directory / "state.json").read_text())["status"] == "failed"


def test_stop_during_pause_cancels_successor(chain, monkeypatch):
    start, calls, directory = chain

    def stop(self, spec, **kwargs):
        self.on_created("example")
        root = Path(self.environment["OVLAB_RUNS_ROOT"]) / "example"
        root.mkdir()
        (root / "STOP").touch()
        raise TrainingPaused("saved")

    monkeypatch.setattr(slurm.ExperimentWorkflow, "run", stop)
    assert start("100")["status"] == "stopped"
    assert calls[-1] == ["scancel", "101"]


def test_cli_json_excludes_plugin_and_child_diagnostics(monkeypatch, capfd):
    from ovlab_benchctl import cli, command_parser
    from ovlab_benchctl.command_protocol import CommandResult

    def noisy(args):
        print("plugin diagnostic")
        subprocess.run([sys.executable, "-c", "print('child diagnostic')"], check=True)
        return CommandResult({"status": "completed"}, True)

    monkeypatch.setattr(command_parser, "dispatch", noisy)
    assert cli.main(["run", SPEC, "--json"]) == 0
    captured = capfd.readouterr()
    assert json.loads(captured.out)["result"]["status"] == "completed"
    assert "plugin diagnostic" in captured.err and "child diagnostic" in captured.err

"""Cooperative leases across independent OVLAB jobs, without requiring local hardware."""
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from ovlab_benchctl.compose_execution import ComposeDeployment
from ovlab_benchctl.evaluation_plan import EvaluationDeploymentError
from ovlab_benchctl.gpu_leases import lease_gpus
from ovlab_benchctl.training_deployment import TrainingDeployment, _same_resume_plan
from ovlab_core.artifact_identity import identity
from ovlab_execution_sdk import ExecutionCompatibilityError, RuntimeRequirements


def _occupy(environment, ready, release):
    with lease_gpus(environment):
        ready.set()
        release.wait(20)


@pytest.mark.parametrize("crash", [False, True])
def test_exclusive_across_processes_with_release_after_exit(tmp_path, crash):
    context = get_context("spawn")
    ready, release = context.Event(), context.Event()
    environment = {"OVLAB_DATA_ROOT": str(tmp_path), "OVLAB_GPU_POOL": "1,3"}
    child = context.Process(target=_occupy, args=(environment, ready, release))
    child.start()
    try:
        assert ready.wait(15)
        with lease_gpus(environment, timeout=0) as selected:
            assert selected == ("3",)
        with pytest.raises(TimeoutError), lease_gpus(environment, count=2, timeout=0):
            pytest.fail("partial assignment")
        if crash:
            child.kill()
    finally:
        if not crash:
            release.set()
        child.join(timeout=10)
        if child.is_alive():
            child.kill()
            child.join()
    assert crash or child.exitcode == 0
    with lease_gpus(environment, count=2, timeout=0) as selected:
        assert selected == ("1", "3")


def test_cpu_and_external_policy_skip_all_gpu_io(tmp_path):
    environment = {"OVLAB_GPU_POOL": "bad", "OVLAB_DATA_ROOT": str(tmp_path), "SLURM_JOB_ID": "42"}
    with lease_gpus(environment, count=0) as selected:
        assert selected == ()
    deployment = ComposeDeployment(tmp_path, environment=environment)
    cpu = RuntimeRequirements()
    with deployment._gpu_lease(SimpleNamespace(), cpu, cpu) as device:
        assert device is None
    plan = SimpleNamespace(execution={"policy": {"engine": "external"}})
    with deployment._gpu_lease(plan, RuntimeRequirements(gpu=True), cpu) as device:
        assert device is None
    assert not list(tmp_path.iterdir())


def test_rollout_leases_one_device_per_worker_and_rejects_compose(tmp_path):
    environment = {"OVLAB_GPU_POOL": "2,3", "OVLAB_DATA_ROOT": str(tmp_path),
                   "OVLAB_ROLLOUT_WORKERS": "2", "OVLAB_GPU_DEVICE": "0"}
    plan = SimpleNamespace(backend="engines", env_file=str(tmp_path / "empty"))
    deployment = ComposeDeployment(tmp_path, environment=environment)
    gpu = RuntimeRequirements(gpu=True)
    with deployment._gpu_lease(plan, gpu, gpu, count=2) as selected:
        assert selected == "2,3"
        with pytest.raises(TimeoutError), lease_gpus(environment, timeout=0):
            pytest.fail("double lease")
    with pytest.raises(ExecutionCompatibilityError, match="only contains"), deployment._gpu_lease(plan, gpu, gpu, count=3):
        pytest.fail("insufficient pool")
    assert deployment.environment["OVLAB_GPU_DEVICE"] == "0"
    plan.backend = "compose"
    with pytest.raises(EvaluationDeploymentError, match="unsupported in Compose"):
        deployment.run(plan)


def test_slurm_uses_logical_indices_but_locks_and_probes_physical_devices(tmp_path):
    environment = {"OVLAB_DATA_ROOT": str(tmp_path), "SLURM_JOB_ID": "5", "CUDA_VISIBLE_DEVICES": "4,2"}
    with lease_gpus(environment, count=2) as selected:
        assert selected == ("0", "1")
        with pytest.raises(TimeoutError), lease_gpus({"OVLAB_GPU_DEVICE": "02"}, data_root=tmp_path, timeout=0):
            pytest.fail("local access to Slurm device")
        commands = []

        def probe(command, **kwargs):
            commands.append(command)
            return SimpleNamespace(returncode=0, stdout="24576" if "--id=4" in command else "12288")

        trainer = TrainingDeployment(tmp_path, environment=environment, runner=probe)
        assert trainer._gpu(selected) == (2, 12.0)
        assert [command[1] for command in commands] == ["--id=4", "--id=2"]
    for patch, match in [({"CUDA_VISIBLE_DEVICES": ""}, "requires a valid"),
                         ({"OVLAB_GPU_POOL": "0,2"}, "outside"),
                         ({"OVLAB_GPU_POOL": "1,01"}, "unique")]:
        with pytest.raises(ExecutionCompatibilityError, match=match), lease_gpus({**environment, **patch}):
            pytest.fail("invalid allocation")


def test_aliases_and_exceptions_cannot_bypass_leases(monkeypatch, tmp_path):
    monkeypatch.setattr("ovlab_benchctl.gpu_leases.subprocess.run", lambda *args, **kwargs: SimpleNamespace(stdout="1\n"))
    with pytest.raises(ExecutionCompatibilityError, match="same device"), lease_gpus(
            {"OVLAB_GPU_POOL": "1,GPU-abcd"}, data_root=tmp_path):
        pytest.fail("duplicate devices")
    with pytest.raises(RuntimeError, match="interrupted"), lease_gpus({"OVLAB_GPU_DEVICE": "GPU-abcd"}, data_root=tmp_path):
        with pytest.raises(TimeoutError), lease_gpus({"OVLAB_GPU_DEVICE": "1"}, data_root=tmp_path, timeout=0):
            pytest.fail("alias lease")
        raise RuntimeError("interrupted")
    with lease_gpus({"OVLAB_GPU_DEVICE": "1"}, data_root=tmp_path, timeout=0) as selected:
        assert selected == ("1",)


def test_resume_allows_only_equivalent_placement_and_derived_identity():
    def plan(devices, *, engine="docker", digest="a", count=2):
        execution = {"resources": {"gpu_count": count},
                     "execution_backend": {"engine": engine, "gpu_device": devices, "origin_image_id": digest}}
        return {"execution": execution, "execution_plan_id": identity("training-execution", execution, 32),
                "scientific": {"seed": 5}}

    original = plan("0,1")
    relocated = plan("2,3")
    assert _same_resume_plan(original, relocated)
    for invalid in (plan("1"), plan(None), plan("2,3", count=1), plan("2,3", engine="apptainer"),
                    plan("2,3", digest="b"), {**relocated, "scientific": {"seed": 6}},
                    {**relocated, "execution_plan_id": original["execution_plan_id"]}):
        assert not _same_resume_plan(original, invalid)


def test_cli_slurm_pool_maps_policy_and_benchmark_workers_once(tmp_path, monkeypatch):
    from ovlab_benchctl.command_parser import build_parser
    from ovlab_benchctl.cli_commands.workflows import workflow_environment
    from ovlab_benchctl.evaluation_execution import EngineEvaluation
    from ovlab_benchctl.execution_jobs import bind_job
    from ovlab_benchctl.rollout_coordinator import _worker_device
    from ovlab_execution_sdk import Artifact, LaunchRequest

    monkeypatch.setattr("ovlab_benchctl.execution_engines.wsl_gpu_runtime", lambda: False)
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")
    monkeypatch.setenv("OVLAB_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OVLAB_GPU_DEVICE", "0")
    for key in ("OVLAB_LOCAL_PROFILE", "OVLAB_EXECUTION_ARTIFACTS", "OVLAB_EXECUTION_ARTIFACTS_SHA256"):
        monkeypatch.delenv(key, raising=False)
    args = build_parser().parse_args(["run", "fixture", "--gpu-pool", "2,0", "--rollout-workers", "2"])
    env = workflow_environment(args)
    deployment = EngineEvaluation(tmp_path, environment=env)
    plan = SimpleNamespace(backend="engines", execution={"policy": {"engine": "apptainer"}})
    gpu = RuntimeRequirements(gpu=True)

    def effective_visibility(selectors):
        request = LaunchRequest("job", Artifact("sif", "/test.sif", "a" * 64), ("worker",),
                                gpu, network="host", gpu_device=selectors)
        engine, bound, manager = bind_job(request, environment=env, binding={"engine": "apptainer"})
        return manager.engines.get(engine).compile(bound).environment["APPTAINERENV_CUDA_VISIBLE_DEVICES"]

    with deployment._gpu_lease(plan, gpu, gpu, count=int(env["OVLAB_ROLLOUT_WORKERS"])) as selectors:
        assert selectors == "2,0"
        benchmark = effective_visibility(selectors)
        assert benchmark == "7,3"
        for rank, logical in enumerate(selectors.split(",")):
            assert effective_visibility(logical) == _worker_device(rank, {"CUDA_VISIBLE_DEVICES": benchmark})
        with lease_gpus(env | {"OVLAB_GPU_POOL": "0,1,2"}, timeout=0) as free:
            assert free == ("1",)
    deployment.environment["OVLAB_GPU_POOL"] = "0,3"
    with pytest.raises(ExecutionCompatibilityError, match="outside"), deployment._gpu_lease(plan, gpu, gpu, count=2):
        pytest.fail("out-of-allocation device")


def test_post_lock_admission_checks_every_physical_gpu(tmp_path, monkeypatch):
    env = {"OVLAB_DATA_ROOT": str(tmp_path), "SLURM_JOB_ID": "901", "CUDA_VISIBLE_DEVICES": "4,7",
           "OVLAB_GPU_POOL": "1,0", "OVLAB_REQUIRE_FREE_GIB": "18"}
    checked = []

    def measure(index, minimum):
        assert minimum == 18
        checked.append(index)
        if index == "7":
            raise ValueError("insufficient free memory")

    monkeypatch.setattr("ovlab_benchctl.workflow_targets.check_vram", measure)
    with pytest.raises(ValueError, match="insufficient free memory"), lease_gpus(env, count=2, timeout=0):
        pytest.fail("first rank cannot fit")
    assert checked == ["7"]
    monkeypatch.setattr("ovlab_benchctl.workflow_targets.check_vram", lambda index, _: checked.append(index))
    with lease_gpus(env, count=2, timeout=0) as chosen:
        assert chosen == ("1", "0")
    assert checked == ["7", "7", "4"]

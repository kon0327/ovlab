"""Qualify a pinned SIF and shared training contracts in a two- or four-GPU Slurm allocation."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal

from ovlab_core.artifact_identity import canonical_json, sha256_file


STEPS = 8
PAUSE_STEP = 4
BASE_LR = {"body": 0.02, "head": 0.08}
SOURCE_PATHS = ("benchctl", "core", "execution-sdk", "policy-sdk")


def selectors(world_size):
    return ",".join(map(str, range(world_size)))


def launch(args):
    from ovlab_benchctl.execution_jobs import run_job
    from ovlab_execution_sdk import Artifact, LaunchRequest, RuntimeMount, RuntimeRequirements

    world_size = args.world_size
    source = Path(__file__).resolve().parent
    evidence = args.evidence.resolve()
    source_id = sha256_file(source / "source.sha256")
    container_source = "/opt/ovlab"
    phases = ("baseline", "pause") if args.phase == "start" else ("resume",)
    for phase in phases:
        request = LaunchRequest(
            f"ovlab-ddp-smoke-{phase}", Artifact("sif", str(args.image.resolve()), args.sha256),
            ("python", "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world_size}",
             f"{container_source}/leonardo-training-smoke.py", "train", phase),
            RuntimeRequirements(gpu=True, mounts=(
                RuntimeMount(str(source), container_source),
                RuntimeMount(str(evidence), "/evidence", read_only=False),
            )),
            {"PYTHONPATH": ":".join(f"{container_source}/{name}" for name in SOURCE_PATHS),
             "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "1", "NCCL_ALGO": "Ring",
             "NCCL_SOCKET_IFNAME": "lo", "OVLAB_SMOKE_SOURCE": source_id,
             "OVLAB_SMOKE_SLURM_JOB": os.environ["SLURM_JOB_ID"]},
            network="host", gpu_device=selectors(world_size),
        )
        result = run_job(request, environment=os.environ,
                         binding={"engine": "apptainer", "executable": args.executable}, timeout=180)
        (evidence / f"{phase}-receipt.json").write_bytes(canonical_json(result.receipt))
        paused = evidence / "resumed" / "paused.json"
        if result.returncode or (phase == "pause" and not paused.is_file()):
            raise RuntimeError(f"{phase} failed with container exit {result.returncode}")
        if phase == "pause":
            with (paused.parent / "metrics.jsonl").open("ab") as stream:
                stream.write(b'{"uncommitted":true}\n')
    if args.phase == "finish":
        verify(evidence, args.sha256, source_id, world_size)


def digest_parameters(model):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(phase):
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel

    from ovlab_policy_sdk.training_data import TrainingBatchPlan
    from ovlab_policy_sdk.training_optimization import LearningRateSchedule, clip_training_gradients
    from ovlab_policy_sdk.training_resume import TrainingPaused, TrainingRecovery, recovery_lock

    world_size = int(os.environ["WORLD_SIZE"])
    if torch.cuda.device_count() != world_size:
        raise RuntimeError(f"expected exactly {world_size} CUDA devices")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl")
    try:
        device = torch.device("cuda", rank)
        # A collective with a known answer detects rank/device and communication failures.
        total = torch.tensor(rank + 1, device=device)
        dist.all_reduce(total)
        if total.item() != sum(range(1, world_size + 1)) or dist.get_world_size() != world_size:
            raise RuntimeError("unexpected NCCL collective result")
        torch.manual_seed(7)
        random.seed(23 + rank)
        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Dropout(.25), nn.Linear(8, 1)).to(device)
        model = DistributedDataParallel(model, device_ids=[rank])
        groups = {"body": tuple(model.module[0].parameters()), "head": tuple(model.module[3].parameters())}
        optimizer = torch.optim.AdamW([{"name": name, "params": params, "lr": BASE_LR[name]}
                                       for name, params in groups.items()])
        dataset = torch.arange(64, dtype=torch.float32).reshape(16, 4) / 32
        manifest = hashlib.sha256(dataset.numpy().tobytes()).hexdigest()
        batches = TrainingBatchPlan(manifest, len(dataset), batch_size=4, seed=19, drop_last=True)
        schedule = LearningRateSchedule(STEPS, "cosine", warmup_steps=2, min_lr_ratio=.1)
        backend = json.loads(os.environ["OVLAB_EXECUTION_BACKEND"])
        contract = {"dataset": batches.document(), "schedule": schedule.document(), "base_lr": BASE_LR,
                    "clipping": {"per_group": True, "max_norm": .05}, "source": os.environ["OVLAB_SMOKE_SOURCE"],
                    "sif": backend["artifact"]["sha256"], "world_size": world_size, "torch": torch.__version__}
        root = Path("/evidence") / ("baseline" if phase == "baseline" else "resumed")
        root.mkdir(exist_ok=True)
        with recovery_lock(root) if rank == 0 else nullcontext():
            recovery = TrainingRecovery(root, contract, every_steps=3)
            step, cursor = 0, batches.start()
            if phase == "resume":
                point = recovery.restore() if rank == 0 else None
                state_file = [str(point.path) if point else None]
                dist.broadcast_object_list(state_file, src=0)
                if state_file[0] is None:
                    raise RuntimeError("resume requires a committed checkpoint")
                state = torch.load(state_file[0], map_location="cpu", weights_only=True)
                step, cursor = state["step"], batches.restore(state["cursor"])
                if step != PAUSE_STEP or (cursor.epoch, cursor.batch) != (1, 0):
                    raise RuntimeError("unexpected recovery step or cursor")
                model.module.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                torch.cuda.set_rng_state(state["rng"][rank]["cuda"], device)
                random.setstate(state["rng"][rank]["python"])
            elif rank == 0:
                recovery.metrics.touch(exist_ok=False)
                recovery.restore()

            signal.signal(signal.SIGUSR1, lambda *_: recovery.request_stop())
            start_step = step
            while step < STEPS:
                step += 1
                batch = next(batches.batches(cursor))
                indices = batch[rank::world_size]
                values = dataset[list(indices)].to(device) + random.random() / 100
                rates = {name: lr * schedule.factor(step) for name, lr in BASE_LR.items()}
                for group in optimizer.param_groups:
                    group["lr"] = rates[group["name"]]
                optimizer.zero_grad()
                loss = (model(values) - 5 * values.sum(dim=1, keepdim=True)).square().mean()
                loss.backward()
                clipping = clip_training_gradients(groups, max_norm=.05, per_group=True)
                optimizer.step()
                cursor = batches.advance(cursor, 1)
                local = {"indices": indices, "loss": float(loss.detach()), "weights": digest_parameters(model.module),
                         "norms": dict(clipping.group_norms), "clipped": clipping.clipped_groups}
                ranks = [None] * world_size
                dist.all_gather_object(ranks, local)
                rng = [None] * world_size
                dist.all_gather_object(rng, {"cuda": torch.cuda.get_rng_state(device), "python": random.getstate()})
                stop = torch.zeros((), dtype=torch.int, device=device)
                if rank == 0:
                    if phase == "pause" and step == PAUSE_STEP:
                        signal.raise_signal(signal.SIGUSR1)
                    if recovery.stop_requested:
                        stop.fill_(1)
                    with recovery.metrics.open("ab") as stream:
                        stream.write(canonical_json({"step": step, "batch": batch, "lr": rates, "ranks": ranks}))
                    try:
                        recovery.checkpoint(step, lambda path: torch.save({
                            "model": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                            "rng": rng, "step": step, "cursor": cursor.document(),
                        }, path))
                    except TrainingPaused:
                        (root / "paused.json").write_bytes(canonical_json({"step": step, "signal": "SIGUSR1"}))
                dist.broadcast(stop, src=0)
                if stop.item():
                    return
            if rank == 0:
                (root / "done.json").write_bytes(canonical_json({"start_step": start_step, "steps": step,
                    "weights": digest_parameters(model.module), "slurm_job": os.environ["OVLAB_SMOKE_SLURM_JOB"],
                    "device_names": [torch.cuda.get_device_name(i) for i in range(world_size)],
                    "torch": torch.__version__, "cuda": torch.version.cuda, "nccl": torch.cuda.nccl.version(),
                    "host": os.uname().nodename, "contract": contract}))
    finally:
        dist.destroy_process_group()


def verify(evidence, image_id, source_id, world_size):
    def read(name):
        return json.loads((evidence / name).read_bytes())

    baseline, resumed = (read(f"{name}/done.json") for name in ("baseline", "resumed"))
    assert baseline["slurm_job"] != resumed["slurm_job"]
    assert (baseline["start_step"], resumed["start_step"], resumed["steps"]) == (0, PAUSE_STEP, STEPS)
    assert baseline["weights"] == resumed["weights"] and baseline["contract"] == resumed["contract"]
    assert baseline["contract"]["world_size"] == world_size
    assert baseline["contract"]["sif"] == image_id and baseline["contract"]["source"] == source_id
    reference = (evidence / "baseline" / "metrics.jsonl").read_bytes()
    assert reference == (evidence / "resumed" / "metrics.jsonl").read_bytes()
    rows = [json.loads(line) for line in reference.splitlines()]
    assert [row["step"] for row in rows] == list(range(1, STEPS + 1))
    for row in rows:
        step = row["step"]
        expected = step / 2 if step <= 2 else .1 + .9 * (1 + math.cos(math.pi * (step - 2) / 6)) / 2
        for name, lr in BASE_LR.items():
            assert math.isclose(row["lr"][name], lr * expected, rel_tol=1e-14)
        ranks = row["ranks"]
        assert len(ranks) == world_size
        for rank, actual in enumerate(ranks):
            assert actual["indices"] == row["batch"][rank::world_size]
            assert actual["weights"] == ranks[0]["weights"] and actual["norms"] == ranks[0]["norms"]
            assert set(actual["clipped"]) == {name for name, norm in actual["norms"].items() if norm > .05}
    assert any(row["ranks"][0]["clipped"] for row in rows)
    for phase in ("baseline", "pause", "resume"):
        receipt = read(f"{phase}-receipt.json")
        assert receipt["exit_code"] == 0 and receipt["artifact"]["sha256"] == image_id
        gpu = receipt["placement"]["scheduler_gpu"]
        assert gpu["requested"] == selectors(world_size)
        assert len(set(gpu["visible_devices"])) == world_size
        assert gpu["selected"].split(",") == gpu["visible_devices"]
    summary = {"status": "passed", "baseline": baseline, "resumed": resumed,
               "pause": read("resumed/paused.json"), "metrics_sha256": hashlib.sha256(reference).hexdigest()}
    (evidence / "summary.json").write_bytes(canonical_json(summary))
    print(f"OVLAB {world_size}-GPU TRAINING AND RESUME PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    host = subcommands.add_parser("launch")
    host.add_argument("phase", choices=("start", "finish"))
    host.add_argument("image", type=Path)
    host.add_argument("sha256")
    host.add_argument("evidence", type=Path)
    host.add_argument("--world-size", type=int, choices=(2, 4), default=2)
    host.add_argument("--executable", default="singularity")
    worker = subcommands.add_parser("train")
    worker.add_argument("phase", choices=("baseline", "pause", "resume"))
    arguments = parser.parse_args()
    if arguments.command == "launch":
        launch(arguments)
    else:
        train(arguments.phase)

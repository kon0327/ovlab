"""Unified runs, experiment planning and Slurm scheduling."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..command_protocol import CliUsageError
from . import shared


def _placement_options(parser):
    parser.add_argument("--gpu-pool", help="ordered GPU indices or UUIDs, comma-separated (logical indices inside Slurm)")
    parser.add_argument("--rollout-workers", type=int, help="opt in to resumable evaluation with 1–64 workers")
    parser.add_argument("--rollout-block-size", type=int, help="episodes per rollout unit (default 1)")


def workflow_environment(args):
    env = dict(os.environ)
    if args.gpu_pool is not None:
        env["OVLAB_GPU_POOL"] = args.gpu_pool
    if "OVLAB_GPU_POOL" in env:
        from ovlab_execution_sdk.contracts import gpu_device_list
        try:
            gpu_device_list(env["OVLAB_GPU_POOL"])
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
    for name in ("rollout_workers", "rollout_block_size"):
        key = "OVLAB_" + name.upper()
        if getattr(args, name) is not None:
            env[key] = str(getattr(args, name))
        if key in env and (not re.fullmatch("[1-9][0-9]*", env[key])
                           or (name == "rollout_workers" and int(env[key]) > 64)):
            raise CliUsageError(f"invalid {key}, expected a positive integer (maximum 64 workers)")
    if "OVLAB_ROLLOUT_BLOCK_SIZE" in env and "OVLAB_ROLLOUT_WORKERS" not in env:
        raise CliUsageError("--rollout-block-size requires --rollout-workers")
    return env


def register_experiment(commands):
    experiment = commands.add_parser("experiment", help="plan and run hierarchical YAML or JSON experiments")
    experiment.set_defaults(handler=_experiment)
    experiment_commands = experiment.add_subparsers(dest="experiment_command", required=True)
    for operation in ("plan", "run"):
        command = experiment_commands.add_parser(operation, help=f"{operation} an experiment tree")
        shared.primary_argument(command, "--spec", "spec", "SPEC", help="ovlab.experiment/v1 YAML or JSON file")
        command.add_argument("--node", help="slash-separated node path; omit for the root")
        command.add_argument("--node-only", action="store_true", help="run only the selected node, without descendants")
        execution = command.add_mutually_exclusive_group()
        execution.add_argument("--sequential", action="store_true", help="run one phase at a time")
        execution.add_argument("--max-workers", type=int, metavar="N", help="maximum concurrent phases (default: 2; 1–32)")
        _placement_options(command)
        if operation == "run":
            command.add_argument("--dry-run", action="store_true", help="resolve and validate without writing or starting workloads")
        shared.output_options(command)


def _experiment(args):
    from ..experiment_workflow import ExperimentWorkflow
    workflow = ExperimentWorkflow(shared.repository_root(), environment=workflow_environment(args))
    if args.experiment_command == "plan":
        return workflow.plan(args.spec, node=args.node, node_only=args.node_only,
                             sequential=args.sequential, max_workers=args.max_workers)
    with shared.interruptible():
        result = workflow.run(args.spec, node=args.node, node_only=args.node_only, dry_run=args.dry_run,
                              sequential=args.sequential, max_workers=args.max_workers)
    return result


def register_launchers(commands):
    unified = commands.add_parser(
        "run", help="run any training, evaluation, or hierarchical experiment",
        description="Resolve an experiment configuration and execute its complete tree. "
                    "Model, runtime, and scheduling settings belong in the configuration.",
    )
    unified.set_defaults(handler=_run)
    unified.add_argument("target", metavar="EXPERIMENT", help="YAML path, workflow JSON, or unique experiment name; run or experiment ID/hash with --verify")
    mode = unified.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="resolve and display the complete plan without starting workloads")
    mode.add_argument("--verify", action="store_true", help="validate a configuration, or verify the canonical artifacts of an existing run or experiment")
    unified.add_argument("--resume", action="store_true", help="continue an existing experiment ID using its saved graph")
    unified.add_argument("--detach", action="store_true", help="start a supervised background run")
    unified.add_argument("--target", dest="run_target", metavar="NAME|PATH", help="local ovlab.target/v1 placement")
    _placement_options(unified)
    shared.output_options(unified)

    jobs = commands.add_parser("jobs", help="inspect and cancel detached workflows")
    sub = jobs.add_subparsers(dest="jobs_command", required=True)
    for action in ("list", "status", "logs", "cancel"):
        command = sub.add_parser(action)
        command.set_defaults(handler=_jobs)
        if action != "list":
            command.add_argument("job_id")
        if action == "logs":
            command.add_argument("--lines", type=int, default=100)
        shared.output_options(command)

    slurm = commands.add_parser("slurm", help="schedule a bounded workflow chain from a shared checkout")
    slurm.set_defaults(handler=_slurm)
    scheduler = slurm.add_subparsers(dest="slurm_command", required=True)
    submit = scheduler.add_parser("submit", help="plan and submit the first segment")
    submit.add_argument("target", metavar="EXPERIMENT")
    submit.add_argument("--resume", action="store_true", help="schedule an existing experiment ID")
    for option in ("account", "partition", "qos"):
        submit.add_argument("--" + option)
    submit.add_argument("--time", required=True, metavar="HH:MM:SS")
    submit.add_argument("--gpus", type=int, default=1)
    submit.add_argument("--cpus-per-task", type=int, default=4)
    submit.add_argument("--warning-seconds", type=int, default=600)
    submit.add_argument("--max-segments", type=int, required=True)
    submit.add_argument("--dry-run", action="store_true")
    _placement_options(submit)
    shared.output_options(submit)
    segment = scheduler.add_parser("segment", help="execute a scheduled segment inside its allocation")
    segment.add_argument("directory", type=Path)
    segment.add_argument("ordinal", type=int)
    segment.add_argument("digest")
    shared.output_options(segment)


def _jobs(args):
    from ..workflow_jobs import WorkflowJobs
    jobs = WorkflowJobs(shared.repository_root(), os.environ)
    if args.jobs_command == "list":
        return jobs.list()
    if args.jobs_command == "logs":
        return {"lines": jobs.logs(args.job_id, args.lines)}
    if args.jobs_command == "status":
        return jobs.progress(args.job_id)
    return jobs.cancel(args.job_id)


def _run(args):
    from ..experiment_workflow import ExperimentWorkflow
    root = shared.repository_root()
    env = workflow_environment(args)
    if args.detach and (args.plan or args.verify):
        raise CliUsageError("--detach cannot be combined with --plan or --verify")
    if args.run_target and (args.resume or args.verify or args.gpu_pool is not None):
        raise CliUsageError("--target conflicts with --resume, --verify and --gpu-pool")
    placement = {"target": args.run_target} if args.run_target else {}
    workflow = ExperimentWorkflow(root, environment=env, **placement)
    if args.verify and args.resume:
        raise CliUsageError("--verify and --resume are mutually exclusive")
    if args.verify:
        return workflow.verify(args.target)
    if args.plan or args.detach:
        plan = workflow.resume(args.target, dry_run=True) if args.resume else workflow.plan(args.target)
        if args.detach:
            from ..workflow_jobs import WorkflowJobs
            return WorkflowJobs(root, env).start(plan, resume=args.resume)
        return plan
    with shared.interruptible():
        result = workflow.resume(args.target) if args.resume else workflow.run(args.target)
    return result


def _slurm(args):
    from ..workflow_slurm import submit, segment
    if args.slurm_command == "submit":
        result = submit(shared.repository_root(), args, workflow_environment(args))
    else:
        result = segment(shared.repository_root(), args.directory, args.ordinal, args.digest)
    return result

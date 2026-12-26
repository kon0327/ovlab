"""Evaluation, deployment and internal service operations."""

from __future__ import annotations

import argparse

from ..command_protocol import CliUsageError
from . import shared


def _validate_port(port):
    if port is not None and not 1 <= port <= 65535:
        raise CliUsageError("port must be in 1..65535")


def register(commands):
    evaluation = commands.add_parser("eval", help="compare and inspect canonical evaluation runs")
    evaluation.set_defaults(handler=_evaluate)
    eval_commands = evaluation.add_subparsers(dest="eval_command", required=True)
    eval_run = eval_commands.add_parser("run", help="run one experiment through Docker Compose")
    eval_run.add_argument("target", metavar="TARGET", help="evaluation configuration path or plugin:// reference")
    eval_run.add_argument(
        "--renderer", help="select an execution alias declared by the benchmark plugin",
    )
    eval_run.add_argument("--execution-profile", help="explicit plugin or local benchmark execution configuration")
    eval_run.add_argument(
        "--quantization", help="override with a quantization profile supported by the selected plugin",
    )
    eval_run.add_argument(
        "--offline",
        action="store_true",
        help="reject a missing checkpoint instead of downloading a pinned, remote/main or latest revision",
    )
    eval_run.add_argument("--project-name")
    eval_run.add_argument("--plan", "--dry-run", dest="dry_run", action="store_true", help="resolve and show the evaluation plan without starting workloads")
    shared.output_options(eval_run)

    for operation in ("inspect", "verify"):
        command = eval_commands.add_parser(operation, help=f"{operation} a canonical evaluation run")
        command.add_argument("target", help="evaluation run path, ID, or hash")
        shared.output_options(command)

    eval_compare = eval_commands.add_parser("compare", help="compare paired successes from two completed evaluations")
    eval_compare.add_argument("reference", help="reference evaluation path, ID, or hash")
    eval_compare.add_argument("variant", help="candidate evaluation path, ID, or hash")
    eval_compare.add_argument("--provider", required=True, help="metric provider with paired success support")
    eval_compare.add_argument("--bootstrap-replicates", type=int, default=10_000)
    eval_compare.add_argument("--bootstrap-seed", type=int, default=0)
    eval_compare.add_argument("--confidence-level", type=float, default=0.95)
    eval_compare.add_argument("--noninferiority-margin", type=float,
                              help="test a prespecified absolute loss in success rate, e.g. 0.05 for five percentage points")
    eval_compare.add_argument("--target-delta", type=float, help="plan a follow-up for an absolute success rate difference, e.g. 0.05")
    eval_compare.add_argument("--power", type=float, help="target power for --target-delta (default 0.8)")
    eval_compare.add_argument("--alpha", type=float, help="two-sided significance level for --target-delta (default 0.05)")
    eval_compare.add_argument("--budget-pairs", type=int, help="estimate GPU hours for this many pairs, rounded up to whole task grids")
    shared.output_options(eval_compare)

    deploy = commands.add_parser("deploy", help="run, connect to and verify model services")
    deploy.set_defaults(handler=_deploy)
    deploy_commands = deploy.add_subparsers(dest="deploy_command", required=True)
    prepare = deploy_commands.add_parser("prepare", help="prepare pinned execution artifacts on the build host")
    preparation = prepare.add_mutually_exclusive_group(required=True)
    preparation.add_argument("--image", action="append", help="explicit local OCI image reference; repeat for each worker")
    preparation.add_argument("--config", help="prepare a portable evaluation configuration and its exact worker images")
    prepare.add_argument("--output", required=True, help="portable SIF cache directory")
    prepare.add_argument("--executable", default="apptainer")
    prepare.add_argument("--compression", choices=("gzip", "zstd"), default="gzip", help="compression for new SIFs; verified cached SIFs are reused")
    prepare.add_argument("--reuse-sif", action="append", default=[], metavar="IMAGE=PATH")
    prepare.add_argument("--dry-run", action="store_true")
    shared.output_options(prepare)
    execute = deploy_commands.add_parser("execute", help="run a pinned prepared evaluation bundle without Docker")
    execute.add_argument("bundle")
    execute.add_argument("--sha256", required=True)
    execute.add_argument("--local-profile")
    execute.add_argument("--data-root")
    execute.add_argument("--runs-root")
    execute.add_argument("--exports-root")
    execute.add_argument("--dry-run", action="store_true")
    shared.output_options(execute)
    serve = deploy_commands.add_parser("serve", help="serve a configured policy in the foreground")
    serve.add_argument("config", help="deployment/evaluation configuration path or plugin:// reference")
    transport = serve.add_mutually_exclusive_group()
    transport.add_argument("--socket")
    transport.add_argument("--port", type=int)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--persistent", action="store_true", help="keep the model ready between client sessions")
    shared.output_options(serve)
    connect = deploy_commands.add_parser("connect", help="check a running policy against an experiment without inference")
    connect.add_argument("target", nargs="?", help="managed deployment ID or configuration; omit for a direct endpoint")
    connect.add_argument("--experiment", required=True, help="evaluation configuration defining the expected interface")
    transport = connect.add_mutually_exclusive_group()
    transport.add_argument("--socket", help="direct Unix socket; defaults to the experiment socket")
    transport.add_argument("--port", type=int, help="direct TCP endpoint")
    connect.add_argument("--host", help="TCP host (default: 127.0.0.1)")
    shared.output_options(connect)
    deploy_run = deploy_commands.add_parser("run", help="build a policy image and start a model service")
    deploy_run.add_argument("target", help="deployment configuration path or plugin:// reference")
    deploy_run.add_argument("--profile", help="local checkpoint profile (overrides OVLAB_LOCAL_PROFILE)")
    deploy_run.add_argument("--quantization", help="quantization profile supported by the selected plugin")
    deploy_run.add_argument("--port", type=int, help="override the published model RPC port")
    deploy_run.add_argument("--offline", action="store_true", help="resolve checkpoints without downloading")
    deploy_run.add_argument("--dry-run", action="store_true", help="show the plan without building or starting containers")
    shared.output_options(deploy_run)
    for operation in ("inspect", "verify", "stop"):
        command = deploy_commands.add_parser(operation, help=f"{operation} a deployed model service")
        command.add_argument("target", help="deployment ID or YAML name/path")
        if operation == "stop":
            command.add_argument("--dry-run", action="store_true")
        shared.output_options(command)

    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.set_defaults(handler=_worker)
    worker_commands = worker.add_subparsers(dest="worker_command", required=True)
    health = worker_commands.add_parser("health", help="internal policy protocol readiness probe")
    transport = health.add_mutually_exclusive_group(required=True)
    transport.add_argument("--socket")
    transport.add_argument("--port", type=int)
    health.add_argument("--host", default="127.0.0.1")
    shared.output_options(health)

    run = commands.add_parser("_native-run", help=argparse.SUPPRESS)
    run.set_defaults(handler=_native_run)
    run.add_argument("target", nargs="?", help="evaluation YAML in experiments/evaluation, or 'inspect'/'verify'")
    run.add_argument("path", nargs="?", help="RUN_PATH, RUN_ID, or RUN_HASH for inspect or verify")
    run.add_argument(
        "--profile", help="local machine YAML (overrides OVLAB_LOCAL_PROFILE and configs/local/profile.yaml)",
    )
    run.add_argument("--output-root")
    run.add_argument("--dry-run", action="store_true")
    shared.output_options(run)


def _evaluate(args):
    if args.eval_command in {"inspect", "verify"}:
        app = shared.application()
        result = app.inspect(args.target) if args.eval_command == "inspect" else app.verify(args.target)
        return result
    if args.eval_command == "compare":
        from ..paired_comparison import compare_evaluation_runs
        settings = {"bootstrap_replicates": args.bootstrap_replicates, "bootstrap_seed": args.bootstrap_seed,
                    "confidence_level": args.confidence_level}
        if args.budget_pairs is not None and args.budget_pairs < 1:
            raise CliUsageError("--budget-pairs requires a positive integer")
        if args.noninferiority_margin is not None:
            if not 0 < args.noninferiority_margin < 1:
                raise CliUsageError("--noninferiority-margin must be a fraction between zero and one")
            settings["noninferiority_margin"] = args.noninferiority_margin
        if args.target_delta is not None:
            power = 0.8 if args.power is None else args.power
            alpha = 0.05 if args.alpha is None else args.alpha
            if not 0 < args.target_delta < 1:
                raise CliUsageError("--target-delta must be a fraction between zero and one")
            if not 0 < alpha < 1 or not max(0.5, alpha) < power < 1:
                raise CliUsageError("require 0 < --alpha < 1 and max(0.5, alpha) < --power < 1")
            settings["sample_size"] = {"target_delta": args.target_delta, "power": power, "alpha": alpha}
        elif args.power is not None or args.alpha is not None:
            raise CliUsageError("--power and --alpha require --target-delta")
        return compare_evaluation_runs(shared.application(), args.reference, args.variant,
                                       provider=args.provider, settings=settings,
                                       budget_pairs=args.budget_pairs)
    from ..deployment import EvaluationDeployment
    deployment = EvaluationDeployment(shared.repository_root())
    plan = deployment.plan(
        args.target,
        renderer=args.renderer,
        execution_profile=args.execution_profile,
        quantization=args.quantization,
        offline=True if args.offline else None,
        project_name=args.project_name,
    )
    with shared.interruptible():
        result = deployment.run(plan, dry_run=args.dry_run)
    return result


def _deploy(args):
    if args.deploy_command == "prepare":
        from ..prepare_execution import prepare_execution_images
        reuse = {}
        for item in args.reuse_sif:
            reference, separator, path = item.partition("=")
            if not separator or not reference or not path or reference in reuse:
                raise ValueError("--reuse-sif requires unique IMAGE=PATH bindings")
            reuse[reference] = path
        if args.config:
            from ..execution_bundle import prepare_evaluation_bundle
            return prepare_evaluation_bundle(shared.repository_root(), args.config, args.output, executable=args.executable,
                reuse=reuse, dry_run=args.dry_run, compression=args.compression)
        return prepare_execution_images(args.image, args.output, executable=args.executable,
            reuse=reuse, dry_run=args.dry_run, compression=args.compression)
    if args.deploy_command == "execute":
        from ..execution_bundle import execute_evaluation_bundle
        with shared.interruptible():
            result = execute_evaluation_bundle(args.bundle, args.sha256, local_profile=args.local_profile,
                data_root=args.data_root, runs_root=args.runs_root, exports_root=args.exports_root,
                dry_run=args.dry_run)
        return result
    if args.deploy_command == "serve":
        _validate_port(args.port)
        with shared.interruptible():
            options = {"host": args.host, "port": args.port, "persistent": args.persistent} if args.port is not None or args.persistent else {}
            result = shared.application().serve(args.config, socket_path=args.socket, **options)
        return result
    if args.deploy_command == "connect":
        _validate_port(args.port)
        if args.target and any(value is not None for value in (args.socket, args.port, args.host)):
            raise CliUsageError("deploy connect accepts a managed deployment or a direct endpoint, not both")
        if args.host is not None and args.port is None:
            raise CliUsageError("deploy connect --host requires --port")
        options = {"socket_path": args.socket} if args.socket is not None else {}
        if args.port is not None:
            options = {"host": args.host or "127.0.0.1", "port": args.port}
        if args.target:
            from ..model_deployment import ModelDeployment
            options = ModelDeployment(shared.repository_root()).connection_endpoint(args.target)
        result = shared.application().connect(args.experiment, **options)
        if args.target:
            result["deployment"] = args.target
        return result
    from ..model_deployment import ModelDeployment
    deployment = ModelDeployment(shared.repository_root())
    if args.deploy_command == "run":
        plan = deployment.plan(args.target, quantization=args.quantization, port=args.port,
                               offline=args.offline, local_profile=args.profile)
        with shared.interruptible():
            result = deployment.run(plan, dry_run=args.dry_run)
    elif args.deploy_command == "inspect":
        result = deployment.inspect(args.target)
    elif args.deploy_command == "verify":
        result = deployment.verify(args.target)
    else:
        result = deployment.stop(args.target, dry_run=args.dry_run)
    return result


def _worker(args):
    _validate_port(args.port)
    options = {"host": args.host, "port": args.port} if args.port is not None else {}
    return shared.application().service_health(args.socket, **options)


def _native_run(args):
    app = shared.application()
    if args.target in {"inspect", "verify"}:
        if args.profile is not None:
            raise CliUsageError("run inspect/verify cannot be combined with --profile")
        if args.path is None:
            raise CliUsageError(f"run {args.target} requires RUN_PATH, RUN_ID, or RUN_HASH")
        result = app.inspect(args.path) if args.target == "inspect" else app.verify(args.path)
    else:
        if args.path is not None:
            raise CliUsageError("run TARGET accepts no second positional argument")
        if args.target is None:
            raise CliUsageError("run requires an experiment YAML TARGET")
        from ..config_paths import resolve_config_path
        config = resolve_config_path(args.target, shared.repository_root(), "experiments/evaluation")
        profile_options = {"local_profile": args.profile} if args.profile is not None else {}
        if args.dry_run:
            result = app.execution_plan(config, output_root=args.output_root, **profile_options)
        else:
            with shared.interruptible():
                result = app.run(config, output_root=args.output_root, **profile_options)
            from ..wandb_tracking import track_run
            tracking = track_run("eval", result["run_path"]) if "run_path" in result else None
            if tracking:
                result["wandb"] = tracking
    return result

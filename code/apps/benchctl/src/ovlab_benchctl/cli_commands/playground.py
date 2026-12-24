"""Compose an optional local Playground without importing simulator code for other commands."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import signal

from . import shared
from ..command_protocol import CliUsageError


def register(commands):
    parser = commands.add_parser("playground", help="explore LIBERO-Goal in a local browser session",
                                 description="Start a local physics editor. Models are optional.")
    parser.set_defaults(handler=_playground, render="raw")
    parser.add_argument("--port", type=int, default=0, help="loopback UI port (default: choose a free port)")
    parser.add_argument("--seed", type=int, default=0, help="LIBERO and policy seed")
    parser.add_argument("--initial-state", type=int, default=0, help="LIBERO-Goal initial state index")
    parser.add_argument("--renderer", choices=("auto", "software", "system"), default="auto",
                        help="scene rendering only (auto uses Mesa llvmpipe on WSL, system elsewhere)")
    parser.add_argument("--video", "--record-video", action="store_true",
                        help="record each mission's main camera as MP4 (default 5 fps)")
    parser.add_argument("--video-fps", type=int, choices=(5, 10, 20),
                        help="enable recording at this frame rate in simulation time")
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--demo", action="store_true", help="scripted motion preview without a model")
    endpoint.add_argument("--policy-port", type=int, help="existing OVLAB policy RPC port on 127.0.0.1")
    endpoint.add_argument("--policy-socket", type=Path, help="existing local OVLAB policy RPC socket")
    endpoint.add_argument("--deploy", metavar="PLUGIN_OR_YAML", help="start a model until shutdown or reuse a running service")
    parser.add_argument("--deploy-port", type=int, help="override the model port for --deploy")
    parser.add_argument("--quantization", help="override the inference precision for --deploy")
    parser.add_argument("--no-build", action="store_true", help="use an existing model image for --deploy")
    parser.add_argument("--profile", help="local checkpoint profile for CLI and UI deployments")
    parser.add_argument("--offline", action="store_true", help="disable checkpoint downloads for CLI and UI deployments")
    stop = parser.add_subparsers(dest="playground_command").add_parser(
        "stop", help="stop local Playground sessions and the models they started",
        description="Stop this user's Playground sessions and their model services in this checkout.")
    stop.set_defaults(handler=_stop, render=None)
    shared.output_options(stop, detail=False)


def _stop(args):
    from ..playground_runtime import playground_deployment, stop

    return stop(playground_deployment(shared.repository_root()))


def _episode_metrics(root, catalog):
    from ..metric_runtime import episode_evaluator

    reference = "module://metrics-standard/metric-set/default.yaml"
    return reference, episode_evaluator(reference, root, catalog=catalog, environment=os.environ)


def _playground(args):
    if not args.deploy and (args.deploy_port is not None or args.quantization or args.no_build):
        raise CliUsageError("--deploy-port, --quantization and --no-build require --deploy")
    if not 0 <= args.port <= 65535 or (args.policy_port is not None and not 1 <= args.policy_port <= 65535):
        raise CliUsageError("Choose ports in 1..65535 or --port 0 for automatic assignment")
    if not 0 <= args.seed < 2**32 or args.initial_state < 0:
        raise CliUsageError("Choose an unsigned 32-bit seed and a non-negative initial state")
    from ..playground_models import PlaygroundModels
    from ..playground_runtime import running

    root = shared.repository_root()
    models = PlaygroundModels(root, {}, profile=args.profile, offline=args.offline)
    with shared.interruptible(), running(models.owner):
        try:
            _serve(args, root, models)
        except KeyboardInterrupt:
            # Startup can be interrupted before the event loop takes over.
            print("\nShutting down Playground…", flush=True)
        finally:
            if models.started:
                models.shutdown()
    return "Playground stopped."


def _configure_renderer(mode, *, wsl, environment):
    # WSLg's D3D12 driver can segfault during offscreen context creation.
    # Select Mesa's CPU driver before importing any native simulator modules.
    environment.setdefault("MUJOCO_GL", "egl")
    overrides = ("GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE", "MESA_LOADER_DRIVER_OVERRIDE", "MUJOCO_EGL_DEVICE_ID")
    if mode == "auto" and wsl and environment["MUJOCO_GL"].lower() == "egl":
        if not any(environment.get(key) for key in overrides):
            mode = "software"
    if mode != "software":
        return
    environment.pop("MESA_LOADER_DRIVER_OVERRIDE", None)
    environment.pop("MUJOCO_EGL_DEVICE_ID", None)
    environment.update(MUJOCO_GL="egl", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe")
    print("Scene rendering: Mesa llvmpipe (CPU). Model inference settings are unchanged.", flush=True)


def _serve(args, root, models):
    from ..loopback import in_wsl, windows_reaches_session

    wsl = in_wsl()
    _configure_renderer(args.renderer, wsl=wsl, environment=os.environ)

    from ovlab_benchmarks import BenchmarkPlugin
    from ..extensions import ExtensionCatalog

    catalog = ExtensionCatalog(root, offline=True)
    benchmark = "plugin:benchmark:libero/libero"
    plugin = catalog.load_provider(benchmark, expected_kind="benchmark", contract=BenchmarkPlugin)
    reference, evaluate = _episode_metrics(root, catalog)
    policies = models.projects
    for row in catalog.list_projects("plugin"):
        project = row["id"]
        for descriptor in catalog.project_manifest(project)["providers"].values():
            if descriptor["kind"] == "policy":
                families = policies.setdefault(project, [])
                for field in ("family", "config_type"):
                    if descriptor.get(field):
                        families.append(descriptor[field].replace("-", "_"))
    data = Path(os.environ.get("OVLAB_DATA_ROOT", root.parent / "ovlab-data")).expanduser()
    runs = Path(os.environ.get("OVLAB_RUNS_ROOT", data / "runs")).expanduser().resolve()
    exports = Path(os.environ.get("OVLAB_EXPORTS_ROOT", runs.parent / "exports")).expanduser().resolve()
    if runs.is_relative_to(exports) or exports.is_relative_to(runs):
        raise CliUsageError("Playground requires disjoint runs and exports directories")

    try:
        from ovlab_playground.libero_goal import LiberoGoal
        from ovlab_playground.mission import MotionPreview
        from ovlab_playground.server import PlaygroundServer
        from ovlab_playground.session import Session
        from ovlab_remote_policy import RemotePolicyAdapter, TcpPolicyClient, UnixPolicyClient
    except ImportError as exc:
        raise RuntimeError(f"Playground requires a LIBERO runtime and websockets. "
                           f"See code/apps/playground/README.md ({exc})") from exc

    with ExitStack() as stack:
        if args.deploy:
            args.policy_port = models.start_cli(args)
        print("Loading LIBERO-Goal…", flush=True)
        simulator = LiberoGoal(plugin, args.seed, args.initial_state)
        stack.callback(simulator.close)

        def connect_port(port):
            return RemotePolicyAdapter(TcpPolicyClient("127.0.0.1", port, request_timeout_s=10))

        policy = None
        if args.demo:
            policy = MotionPreview(simulator.capabilities)
        elif args.policy_port or args.policy_socket:
            client = (TcpPolicyClient("127.0.0.1", args.policy_port, request_timeout_s=300)
                      if args.policy_port else UnixPolicyClient(args.policy_socket, request_timeout_s=300))
            policy = RemotePolicyAdapter(client)
        if policy is not None:
            stack.callback(policy.close)
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playground-policy")
        session = Session(simulator, policy, runs, exports, seed=args.seed, evaluate=evaluate,
                          worker=worker, connect_port=connect_port, initial_port=args.policy_port,
                          providers={"benchmark": benchmark, "metrics": reference, "policies": policies})
        if args.video or args.video_fps:
            session.records.configure_video(args.video_fps or 5)
            print(f"Recording at {session.records.video_fps} fps · {session.records.reports}", flush=True)

        def finish_session():
            with ExitStack() as adapters:
                for adapter, _, _ in session.models.values():
                    if adapter is not None and adapter is not policy:
                        adapters.callback(adapter.close)
                adapters.callback(worker.shutdown)
                if session.mission:
                    print("Saving the current mission and any recording…", flush=True)
                    session.command({"type": "mission.stop"})
                    if session.records.video_error:
                        raise RuntimeError(session.records.video_error)

        stack.callback(finish_session)
        server = PlaygroundServer(session, root / "code/apps/playground-ui", deployments=models)

        async def cleanup():
            try:
                # MuJoCo must release its context on the thread that created it.
                stack.close()
            finally:
                stopped = await asyncio.to_thread(models.shutdown)
                if stopped:
                    print("Stopped models  " + ", ".join(stopped), flush=True)

        async def serve():
            loop = asyncio.get_running_loop()
            # Defer signals to a safe point between simulation steps. Repeated
            # requests can't interrupt the final snapshot or MP4 trailer.
            for signum in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(signum, server.stopping.set)
            try:
                await server.run(args.port, cleanup=cleanup, check_loopback=windows_reaches_session if wsl else None)
            finally:
                models.closing = True

        asyncio.run(serve())

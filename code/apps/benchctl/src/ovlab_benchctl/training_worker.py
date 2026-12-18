"""Foreground container workers for training and checkpoint finalization."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import json
from pathlib import Path
import signal
import sys

from ovlab_policy_sdk.training_resume import (
    PAUSED_EXIT_CODE, TrainingPaused, TrainingRecovery, periodic_recovery_options, recovery_lock,
)
from ovlab_policy_sdk.training_support import ResumableTrainerAdapter, TrainingRunContext

from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from ovlab_core.artifact_identity import atomic_json, sha256_file
from .training_runs import (
    CheckpointBundleStore,
    TrainingRunStore,
)


def _context(root: Path) -> TrainingRunContext:
    plan = json.loads((root / "training-plan.json").read_text(encoding="utf-8"))
    return TrainingRunContext(run_id=root.name, root=root, plan=plan)


class _ConsoleTee:
    def __init__(self, console, log, progress_state=None):
        self.console, self.log = console, log
        self.progress_state = progress_state if progress_state is not None else {}

    def register_progress(self, progress):
        self.progress_state["active"] = progress

    def unregister_progress(self, progress):
        if self.progress_state.get("active") is progress:
            self.progress_state.pop("active")

    def write(self, value):
        self.log.write(value)
        self.log.flush()
        progress = self.progress_state.get("active")
        if progress is not None:
            progress.prepare_external_write(value)
        return self.console.write(value)

    def flush(self):
        self.log.flush()
        self.console.flush()

    def isatty(self):
        return False  # Persist readable progress lines in canonical evidence.

    def __getattr__(self, name):
        return getattr(self.console, name)


def train(root: Path) -> int:
    options = periodic_recovery_options(_context(root).plan)
    if options is None:
        return _logged_train(root)
    with recovery_lock(root):
        if _ready_for_finalizer(root):
            return 0
        return _logged_train(root, recovery_options=options)


def _logged_train(root: Path, *, recovery_options=None) -> int:
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "stdout.log").open("a", buffering=1) as stdout_log, (logs / "stderr.log").open("a", buffering=1) as stderr_log:
        progress_state = {}
        with redirect_stdout(_ConsoleTee(sys.stdout, stdout_log, progress_state)), redirect_stderr(_ConsoleTee(sys.stderr, stderr_log, progress_state)):
            return _train(root, recovery_options=recovery_options)


def _ready_for_finalizer(root: Path) -> bool:
    marker = root / "recovery" / "trainer-complete.json"
    if marker.is_symlink():
        raise TrainingRuntimeError("trainer completion marker is a symbolic link")
    if not marker.exists():
        return False
    if json.loads(marker.read_text(encoding="utf-8")) != {"plan_sha256": sha256_file(root / "training-plan.json")}:
        raise TrainingRuntimeError("completed trainer belongs to a different plan")
    return True


@contextmanager
def _stop_signals(recovery):
    if recovery is None:
        yield
        return

    def request_stop(_signum, _frame):
        recovery.request_stop()

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _train(root: Path, *, recovery_options=None) -> int:
    context = _context(root)
    store = TrainingRunStore(root.parent.parent.parent, training_runs_root=root.parent)
    from .training_plugins import backend_for_plan
    adapter = backend_for_plan(context.plan).create_trainer()
    try:
        from .training_quantization import training_quantizer
        context.quantizer = training_quantizer(context.plan, create=True)
        if recovery_options is not None:
            if not isinstance(adapter, ResumableTrainerAdapter):
                raise TrainingRuntimeError("this training plugin does not support periodic recovery")
            runtime_identity = adapter.recovery_identity(context.plan)
            if not runtime_identity:
                raise TrainingRuntimeError("resumable trainer must declare its recovery identity")
            from .training_pause import pause_probe
            context.recovery = TrainingRecovery(root, {
                "run_id": context.run_id,
                "scientific": context.plan["scientific"],
                "image_identity": context.plan.get("execution", {}).get("image_identity"),
                "runtime": runtime_identity,
            }, should_stop=pause_probe(root), **recovery_options)
        with _stop_signals(context.recovery):
            adapter.preflight(context.plan)
            store.event(root, "preparing")
            point = context.recovery.restore() if context.recovery is not None else None
            adapter.initialize(context.plan, context)
            if point is not None:
                adapter.restore_training_state(context, point.path, point.step)
                store.event(root, "resumed", {"optimizer_step": point.step})
            store.event(root, "running")
            adapter.train(context.plan, context)
            adapter.finalize(context)
    except TrainingPaused as exc:
        point = context.recovery.point if context.recovery is not None else None
        if point is None or not context.recovery.stop_requested:
            store.fail(context, exc)
            return 1
        store.pause(context, point.step)
        return PAUSED_EXIT_CODE
    except KeyboardInterrupt as exc:
        adapter.interrupt(context)
        store.fail(context, exc, interrupted=True)
        return 130
    except Exception as exc:
        store.fail(context, exc)
        print(f"ovlab training worker: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        adapter.close()
        if context.close_count != 1:
            print(f"ovlab training worker: trainer close count was {context.close_count}, expected 1", file=sys.stderr)
    if context.recovery is not None:
        atomic_json(root / "recovery" / "trainer-complete.json", {"plan_sha256": sha256_file(root / "training-plan.json")}, mode=0o660)
    return 0


def finalize(root: Path, model_data_root: Path) -> int:
    context = _context(root)
    if periodic_recovery_options(context.plan) is not None:
        with recovery_lock(root):
            if not _ready_for_finalizer(root):
                raise TrainingRuntimeError("cannot finalize training before the last segment completes")
            return _finalize(context, model_data_root)
    return _finalize(context, model_data_root)


def _finalize(context: TrainingRunContext, model_data_root: Path) -> int:
    try:
        from .training_quantization import training_quantizer
        training_quantizer(context.plan)
        result = CheckpointBundleStore(model_data_root).finalize(context)
        print(
            "ovlab checkpoint finalized: "
            f"status={result.get('status', 'completed')} "
            f"run={result.get('run_id', context.run_id)} "
            f"checkpoint={result.get('checkpoint_id', 'unknown')}"
        )
        return 0
    except Exception as exc:
        store = TrainingRunStore(model_data_root, training_runs_root=context.root.parent)
        if periodic_recovery_options(context.plan) is not None:
            if not (context.root / "manifest.json").exists():
                store.event(context.root, "finalization_failed", {"type": type(exc).__name__, "message": str(exc)[:4000]})
        else:
            store.fail(context, exc)
        print(f"ovlab checkpoint finalizer: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ovlab-training-worker")
    subcommands = parser.add_subparsers(dest="command", required=True)
    training = subcommands.add_parser("train")
    training.add_argument("--run-root", required=True)
    finalizer = subcommands.add_parser("finalize")
    finalizer.add_argument("--run-root", required=True)
    finalizer.add_argument("--model-data-root", required=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        return train(Path(args.run_root).resolve())
    return finalize(Path(args.run_root).resolve(), Path(args.model_data_root).resolve())


if __name__ == "__main__":
    raise SystemExit(main())

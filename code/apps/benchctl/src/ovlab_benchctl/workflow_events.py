"""Append-only progress, separate from canonical run and report evidence."""

import json
import os

from ovlab_core.experiment_scope import ExperimentScope
from ovlab_policy_sdk.training_support import utc_now


def publish(manifest, event, **fields):
    # A single append per event also works for independent phase processes.
    row = {"schema_version": "ovlab.run-event/v1", "at": utc_now(), "event": event,
           "experiment_id": manifest.parent.name, **fields}
    data = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    fd = os.open(manifest / "events.jsonl", os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, 0o640)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def gpu_event(environment, event):
    from pathlib import Path
    if not environment.get("OVLAB_WORKFLOW_PHASE") or not environment.get("OVLAB_RUNS_ROOT"):
        return
    scope = ExperimentScope.from_environment(environment)
    if scope:
        manifest = Path(environment["OVLAB_RUNS_ROOT"]) / scope.experiment_id / ".experiment"
        publish(manifest, event, node=scope.node_path, phase=environment["OVLAB_WORKFLOW_PHASE"])

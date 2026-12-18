"""Worker signalling and scheduler-independent rollout identities."""
import json

from ovlab_execution_sdk import ExecutionCompatibilityError


class RolloutWorkersRequired(RuntimeError):
    """A managed assembly-only invocation found unfinished units."""

    exit_code = 76


def stable_backend(value):
    """Keep immutable artifacts and site bindings, excluding only scheduler placement."""
    try:
        backend = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ExecutionCompatibilityError("invalid backend identity") from exc
    if not isinstance(backend, dict):
        raise ExecutionCompatibilityError("invalid backend identity")
    backend.pop("scheduler_gpu", None)
    return json.dumps(backend, sort_keys=True, separators=(",", ":"))


def stable_handshake(handshake):
    """Keep live and recorded TCP identities independent of scheduler placement."""
    versions = dict(handshake["runtime_versions"])
    if backend := versions.get("deployment_execution_backend"):
        versions["deployment_execution_backend"] = stable_backend(backend)
    return {**handshake, "runtime_versions": versions}

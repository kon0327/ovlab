"""Estimate dedicated GPU time for the same policy and task mix as a sealed pilot."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

from ovlab_core.policy_evidence import IDENTITY_FIELDS, common_policy_evidence
from ovlab_runner.canonical_readers import (
    MAX_DOCUMENT_BYTES, bounded_file, digest, episode_duration_ns, read_json_with_sha256, sha256,
)
from ovlab_runner.connection import policy_runtime_details, worker_policy_evidence
from ovlab_runner.errors import ArtifactError

from .strict_yaml import loads

if TYPE_CHECKING:
    from .paired_comparison import RolloutEvidence


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _policy_evidence(plan, connection, resolved, started, pairs):
    try:
        observation = policy_runtime_details(connection["metadata"].get("policy_capabilities", {}))
        if "rollout_units" in started:
            # The assembler's process and GPU did not execute the episodes.
            observation = _worker_evidence(started["rollout_units"], pairs)
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(f"invalid rollout worker policy evidence: {exc}") from exc
    observation = observation or {}
    device = observation.get("device")
    policy = _mapping(resolved["scientific_config"]["components"].get("policy"))
    return {
        "policy": connection.get("policy"),
        "provider": policy.get("provider"),
        "policy_configuration_sha256": digest(plan["metadata"].get("policy_configuration") or policy),
        **{key: observation.get(key) for key in IDENTITY_FIELDS},
        "action_execution_policy": plan["action_execution_policy"],
        "device": device if device and device.split(":")[0] == "cuda" else None,
        "gpu_model": observation.get("gpu_model"),
    }


def _worker_evidence(assembly, pairs):
    """Only devices that actually executed the verified rollout grid count."""
    if not isinstance(assembly, dict) or not isinstance(assembly.get("units"), list):
        raise ArtifactError("invalid rollout worker inventory")
    observations, covered = [], set()
    runtimes = _mapping(assembly.get("runtimes"))
    for unit in assembly["units"]:
        if (not isinstance(unit, dict) or not isinstance(unit.get("task_id"), str)
                or not isinstance(unit.get("runtime_sha256"), str)):
            raise ArtifactError("invalid rollout worker identity")
        runtime = runtimes.get(unit["runtime_sha256"])
        if not isinstance(runtime, dict) or digest(runtime) != unit["runtime_sha256"]:
            raise ArtifactError("rollout worker runtime differs from its manifest")
        start, stop = unit.get("start_index"), unit.get("stop_index")
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(pairs):
            raise ArtifactError("invalid rollout worker index range")
        for index in range(start, stop):
            key = unit["task_id"], index
            if key in covered or key not in pairs:
                raise ArtifactError("unexpected rollout worker overlap or task")
            covered.add(key)
        observations.append(worker_policy_evidence(runtime))
    if covered != pairs:
        raise ArtifactError("incomplete rollout worker coverage")
    return common_policy_evidence(observations)


def estimate_rollout_budget(path: Path, *, pairs: int, evidence: RolloutEvidence | None = None) -> dict:
    """Project episode wall times onto the next complete rectangular task grid.

    Each pair uses one episode of this policy. Summing per-episode durations
    preserves the cost of concurrent workers and excludes gaps between retries,
    model startup, report assembly and scheduler overhead. This assumes one
    dedicated GPU per policy worker under the same conditions as the pilot.
    """
    if type(pairs) is not int or pairs < 1:
        raise ValueError("the rollout budget requires a positive integer pair count")
    path = Path(path).resolve()
    if evidence is None:
        from .paired_comparison import read_rollout_evidence
        evidence = read_rollout_evidence(path)

    # Recheck just the consumed files against the already verified seal. The
    # large image arrays do not need a second full inventory traversal.
    seal = bounded_file(path, "integrity.json")
    document, checksum = read_json_with_sha256(seal)
    if checksum != evidence.integrity_sha256:
        raise ArtifactError("rollout budget source differs from the verified pilot")
    inventory = {row["path"]: row["sha256"] for row in document["files"]}

    def verified_json(name):
        data, checksum = read_json_with_sha256(bounded_file(path, name))
        if checksum != inventory.get(name):
            raise ArtifactError(f"rollout budget checksum mismatch for {name}")
        return data

    traces = sorted(name for name in inventory if re.fullmatch(r"tasks/[^/]+/episodes/[^/]+/trace.json", name))
    plan = verified_json("plan.json")
    connection = verified_json("connection.json")
    config = bounded_file(path, "resolved_config.yaml")
    with config.open("rb") as stream:
        raw = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(raw) > MAX_DOCUMENT_BYTES or hashlib.sha256(raw).hexdigest() != inventory.get(config.name):
        raise ArtifactError("rollout budget configuration exceeds size limit or checksum differs")
    resolved = loads(raw.decode("utf-8"), source=str(config))
    started = verified_json("manifest.started.json")
    policy = _policy_evidence(plan, connection, resolved, started, set(evidence.pairs))
    contexts = connection["metadata"]["metric_task_contexts"]
    tasks = plan["selected_task_ids"]
    per_task = (pairs + len(tasks) - 1) // len(tasks)
    rows = {task: {"suite": contexts[task].get("suite_name"), "planned_episodes": per_task,
                   "pilot_episodes": 0, "episode_wall_ns": 0} for task in tasks}
    constrained_tasks = []
    for task, row in rows.items():
        states = _mapping(contexts[task].get("metadata")).get("available_initial_state_count")
        if type(states) is int and states > 0:
            row["available_initial_state_count"] = states
            if per_task > states:
                constrained_tasks.append(task)
    horizons = set()
    seen = set()
    reason = None
    for name in traces:
        trace = verified_json(name)
        episode = trace["episode_context"]
        task = episode["task_id"]
        key = (task, episode["rollout_index"])
        if key in seen or task not in rows:
            raise ArtifactError("rollout budget pilot contains duplicate or unexpected episodes")
        seen.add(key)
        row = rows[task]
        row["pilot_episodes"] += 1
        metadata = trace["metadata"]
        # Trace start/end can be timestamps from different clock domains.
        duration = episode_duration_ns(metadata)
        if not duration:
            reason = "missing_or_invalid_episode_wall_time"
        else:
            row["episode_wall_ns"] += duration
        maximum = metadata.get("task_maximum_steps")
        if maximum is None:
            maximum = plan["default_maximum_episode_steps"]
        if type(maximum) is not int or maximum < 1 or row.setdefault("maximum_episode_steps", maximum) != maximum:
            reason = "missing_or_inconsistent_episode_horizon"
        predictions = trace.get("policy_predictions")
        if not isinstance(predictions, list) or not predictions:
            reason = "missing_prediction_horizon"
            continue
        for prediction in predictions:
            horizon = _mapping(prediction).get("horizon")
            if type(horizon) is not int or horizon < 1:
                reason = "invalid_prediction_horizon"
            else:
                horizons.add(horizon)
    if seen != set(evidence.pairs) or sha256(seal) != evidence.integrity_sha256:
        raise ArtifactError("rollout budget trace coverage or seal differs from the verified pilot")
    if policy["device"] is None:
        reason = "no_cuda_policy_evidence"
    for row in rows.values():
        mean = row.pop("episode_wall_ns") / row["pilot_episodes"] / 1e9
        row["mean_episode_seconds"] = None if reason else mean
        try:
            row["estimated_gpu_hours"] = None if reason else mean * per_task / 3600
        except OverflowError as exc:
            raise ValueError("rollout budget exceeds finite numeric range") from exc
    total = None if reason else sum(row["estimated_gpu_hours"] for row in rows.values())
    if total is not None and not math.isfinite(total):
        raise ValueError("rollout budget exceeds finite numeric range")
    return {
        "method_id": "rollout.task_mean_episode_wall_time/v1",
        "scope": "one dedicated GPU per worker during episodes only, under pilot conditions",
        "run_id": evidence.run_id, "benchmark_plan_id": evidence.benchmark_plan_id,
        "source_integrity_sha256": evidence.integrity_sha256,
        "status": "unavailable" if reason else "estimated", "reason": reason,
        "requested_pairs": pairs, "pairs": per_task * len(tasks),
        "tasks_exceeding_available_initial_states": constrained_tasks,
        "pilot_pairs": len(seen), "prediction_horizons": sorted(horizons),
        **policy, "per_task": rows,
        "estimated_gpu_hours": total,
    }

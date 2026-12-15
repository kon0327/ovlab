"""Read-only paired comparison of verified canonical rollout evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ovlab_core.artifact_identity import SHA256_RE
from ovlab_metric_sdk import PairedSuccessModule
from ovlab_runner.canonical_readers import bounded_file, digest, read_json, sha256, verify_evaluation_run
from ovlab_runner.plan import _hash as evaluation_plan_hash, planned_episode_seed
from ovlab_runner.errors import ArtifactError

from .errors import ConfigCompatibilityError
from .extensions import ExtensionCatalog
from .metric_selection import selected_metric_lock
from .module_catalog import load_module
from .strict_yaml import load


@dataclass(frozen=True, slots=True)
class RolloutEvidence:
    run_id: str
    benchmark_plan_id: str
    integrity_sha256: str
    pairs: tuple[tuple[str, int], ...]
    outcomes: tuple[dict, ...]
    episode_limits: tuple[int, ...]

    def metric_input(self) -> dict:
        return {"run_id": self.run_id, "benchmark_plan_id": self.benchmark_plan_id, "outcomes": self.outcomes}


def _id(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _benchmark_plan(path: Path, plan: dict, connection: dict) -> tuple[str, tuple[tuple[str, int], ...]]:
    try:
        resolved = load(bounded_file(path, "resolved_config.yaml"))
        scientific = resolved["scientific_config"]
        benchmark = scientific["components"]["benchmark"]
        plugin = scientific["benchmark_plugin"]
        identity = plan["metadata"]["benchmark_identity"]
        catalog = plan["metadata"]["benchmark_task_set"]
        tasks = plan["selected_task_ids"]
        rollouts = plan["rollout_count_per_task"]
        task_contexts = connection["metadata"]["metric_task_contexts"]
        if (not isinstance(benchmark, dict) or not benchmark or not isinstance(plugin, dict) or
                not all(_id(identity.get(field)) for field in ("plugin_id", "benchmark_id", "version", "source_revision")) or
                not isinstance(catalog.get("catalog_sha256"), str) or not SHA256_RE.fullmatch(catalog["catalog_sha256"]) or
                plugin.get("catalog_sha256") != catalog["catalog_sha256"]):
            raise ValueError("unresolved benchmark identity or catalog")
        if (not isinstance(tasks, list) or not tasks or any(not _id(task) for task in tasks) or
                len(set(tasks)) != len(tasks) or tasks != connection["selected_task_ids"] or
                not isinstance(task_contexts, dict) or set(task_contexts) != set(tasks) or
                type(rollouts) is not int or rollouts < 1):
            raise ValueError("invalid planned rollout roster")
        # Count actual entries before materializing the grid so a corrupt plan
        # cannot request an arbitrarily large roster from small run evidence.
        if rollouts * len(tasks) != sum(1 for _ in path.glob("tasks/*/episodes/*")):
            raise ValueError("stored episodes do not match the size of the planned roster")
        protocol = {field: plan[field] for field in (
            "base_episode_seed", "default_maximum_episode_steps", "action_execution_policy",
        )}
        if type(protocol["base_episode_seed"]) is not int or protocol["base_episode_seed"] < 0:
            raise ValueError("invalid planned episode seed")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(f"paired comparison requires complete benchmark plan evidence: {path.name}: {exc}") from exc
    benchmark_plan_id = digest({
        "schema_version": "ovlab.benchmark-pairing-plan/v1",
        "benchmark": benchmark, "benchmark_plugin": plugin, "benchmark_identity": identity,
        "benchmark_task_set": catalog, "task_contexts": task_contexts,
        "selected_task_ids": tasks, "rollout_count_per_task": rollouts, "protocol": protocol,
        "contract_version": connection.get("contract_version"),
    })
    return benchmark_plan_id, tuple((task, index) for task in tasks for index in range(rollouts))


def _outcome(root: Path, directory: Path, run_id: str, plan_hash: str, default_limit: int) -> tuple[dict, int]:
    relative = directory.relative_to(root).as_posix()
    trace = read_json(bounded_file(root, f"{relative}/trace.json"))
    for marker, field in (("trace.finalized.json", "raw_trace_finalized"), ("finalized.json", "episode_finalized")):
        if read_json(bounded_file(root, f"{relative}/{marker}")).get(field) is not True:
            raise ArtifactError(f"paired comparison requires finalized episodes: {relative}")
    try:
        identity = trace["episode_context"]
        metadata = trace["metadata"]
        reset = metadata["benchmark_reset"]
        initial_state_id = reset.get("initial_state_id")
        if not _id(initial_state_id):
            raise ValueError("benchmark reset lacks initial_state_id")
        task, index, seed = identity["task_id"], identity["rollout_index"], identity["seed"]
        if (trace.get("schema_version") != "1.0.0" or metadata.get("plan_hash") != plan_hash or
                identity.get("run_id") != run_id or not _id(task) or not _id(identity.get("episode_id")) or
                type(index) is not int or index < 0 or type(seed) is not int or seed < 0):
            raise ValueError("episode identity differs from its plan or run")
        for field, expected in (("task_id", task), ("rollout_index", index), ("episode_seed", seed)):
            if field in reset and (type(reset[field]) is not type(expected) or reset[field] != expected):
                raise ValueError(f"benchmark reset {field} differs from episode context")
        limit = metadata.get("task_maximum_steps")
        if limit is None:
            limit = default_limit
        if type(limit) is not int or limit < 1:
            raise ValueError("invalid episode step limit")
        status = trace["terminal_status"]
        if status not in {"success", "failure", "time_limit"} or trace.get("end_timestamp_ns") is None:
            raise ValueError("episode lacks a completed benchmark outcome")
        success_signals = [signal for signal in trace["evaluation_signals"] if signal["name"] == "benchmark.task_success"]
        if not success_signals or success_signals[-1].get("access") != "evaluation_only":
            raise ValueError("episode lacks the authoritative benchmark success signal")
        success = success_signals[-1].get("value")
        if type(success) is not bool or success != (status == "success"):
            raise ValueError("authoritative success signal disagrees with terminal status")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(f"cannot compare episode {relative}: {exc}") from exc
    return {"task_id": task, "rollout_index": index, "episode_seed": seed,
            "initial_state_id": initial_state_id, "success": success}, limit


def read_rollout_evidence(path: Path) -> RolloutEvidence:
    """Project a complete sealed evaluation to the paired metric input contract."""
    path = Path(path).resolve()
    seal = bounded_file(path, "integrity.json")
    integrity = sha256(seal)
    manifest = verify_evaluation_run(path)
    if manifest.get("status") != "completed" or not _id(manifest.get("run_id")):
        raise ArtifactError("paired comparison requires two completed evaluation runs")
    plan = read_json(bounded_file(path, "plan.json"))
    connection = read_json(bounded_file(path, "connection.json"))
    run_id, plan_hash = manifest["run_id"], manifest.get("plan_hash")
    if (not isinstance(plan_hash, str) or not SHA256_RE.fullmatch(plan_hash) or
            connection.get("plan_hash") != plan_hash or evaluation_plan_hash(plan) != plan_hash or
            plan.get("run_context", {}).get("run_id") != run_id):
        raise ArtifactError(f"evaluation plan identity does not match the run: {path.name}")
    benchmark_plan_id, pairs = _benchmark_plan(path, plan, connection)
    outcomes, limits = {}, {}
    for directory in sorted(path.glob("tasks/*/episodes/*")):
        outcome, limit = _outcome(path, directory, run_id, plan_hash, plan["default_maximum_episode_steps"])
        key = outcome["task_id"], outcome["rollout_index"]
        if limits.setdefault(key[0], limit) != limit:
            raise ArtifactError(f"episode step limits differ within task {key[0]!r}")
        if key in outcomes:
            raise ArtifactError(f"duplicate rollout pair in {run_id}: {key}")
        outcomes[key] = outcome
    if outcomes.keys() != set(pairs) or manifest.get("episode_count") != len(pairs):
        raise ArtifactError(f"stored episodes do not match the planned pair roster: {run_id}")
    task_order = {task: index for index, task in enumerate(plan["selected_task_ids"])}
    for pair, outcome in outcomes.items():
        task, index = pair
        if outcome["episode_seed"] != planned_episode_seed(plan["base_episode_seed"], task, task_order[task], index):
            raise ArtifactError(f"episode seed differs from the planned seed in {run_id}: {pair}")
    if sha256(seal) != integrity:
        raise ArtifactError("evaluation seal changed while reading paired evidence")
    return RolloutEvidence(run_id, benchmark_plan_id, integrity, pairs, tuple(outcomes[key] for key in pairs),
                           tuple(limits[task] for task in plan["selected_task_ids"]))


def _budget(sources, pairs: int, basis: str) -> dict:
    from .rollout_budget import estimate_rollout_budget

    estimates = {
        role: estimate_rollout_budget(path, pairs=pairs, evidence=evidence)
        for role, (path, evidence) in sources.items()
    }
    sizes = {item["pairs"] for item in estimates.values()}
    if len(sizes) != 1:
        raise ArtifactError("paired budget requires the same number of episodes per policy")
    available = all(item["status"] == "estimated" for item in estimates.values())
    return {
        "basis": basis, "requested_pairs": pairs, "pairs": sizes.pop(),
        "status": "estimated" if available else "unavailable",
        "estimated_gpu_hours": sum(item["estimated_gpu_hours"] for item in estimates.values()) if available else None,
        **estimates,
    }


def compare_evaluation_runs(app, reference, variant, *, provider, settings=None, budget_pairs=None) -> dict:
    """Resolve runs and invoke a selected cross-run metric provider against their verified evidence."""
    if budget_pairs is not None and (type(budget_pairs) is not int or budget_pairs < 1):
        raise ValueError("budget_pairs requires a positive integer")
    first_path = app._benchmark_run(reference).path
    second_path = app._benchmark_run(variant).path
    first = read_rollout_evidence(first_path)
    second = read_rollout_evidence(second_path)
    if first.benchmark_plan_id != second.benchmark_plan_id or first.pairs != second.pairs:
        raise ArtifactError("paired comparison requires identical benchmark plans and pair rosters")
    if first.episode_limits != second.episode_limits:
        raise ArtifactError("paired comparison requires matching task episode step limits")
    for key, left, right in zip(first.pairs, first.outcomes, second.outcomes):
        if (left["episode_seed"], left["initial_state_id"]) != (right["episode_seed"], right["initial_state_id"]):
            raise ArtifactError(f"paired comparison found different reset evidence for task {key[0]!r}, rollout {key[1]}")
    catalog = ExtensionCatalog(app.repository_root, environment=app.environment)
    lock = selected_metric_lock(catalog, (provider,))
    implementation = load_module(catalog, provider, expected_kind="metric")
    if not isinstance(implementation, PairedSuccessModule):
        raise ConfigCompatibilityError(f"metric provider {provider} does not support paired success comparison")
    planning = (settings or {}).get("sample_size") is not None
    if planning and not implementation.supports_sample_size:
        raise ConfigCompatibilityError(f"metric provider {provider} does not support sample size planning")
    result = dict(implementation.compare_paired_success(
        first.metric_input(), second.metric_input(), expected_pairs=first.pairs, settings=settings or {},
    ))
    if selected_metric_lock(catalog, (provider,)) != lock:
        raise ConfigCompatibilityError("comparison metric source changed during execution")
    basis = "explicit"
    if planning:
        design = result.get("sample_size")
        if not isinstance(design, dict) or design.get("status") not in {"estimated", "insufficient_data"}:
            raise ConfigCompatibilityError("paired metric returned an invalid sample size plan")
        recommended = design.get("recommended_pairs")
        if ((design["status"] == "estimated" and (type(recommended) is not int or recommended < 1))
                or (design["status"] == "insufficient_data" and recommended is not None)):
            raise ConfigCompatibilityError("paired metric returned an invalid recommended pair count")
        if budget_pairs is None:
            budget_pairs, basis = recommended, "recommended"
    if budget_pairs is not None:
        result["budget"] = _budget({"reference": (first_path, first), "variant": (second_path, second)},
                                   budget_pairs, basis)
    return {**result, "provider": provider, "metric_source_lock": lock,
            "source_integrity_sha256": {"reference": first.integrity_sha256, "variant": second.integrity_sha256}}

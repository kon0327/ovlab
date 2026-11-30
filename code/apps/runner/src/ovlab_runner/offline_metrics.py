"""Replay all recorded metric scopes with explicitly supplied locked methods."""
from __future__ import annotations

import json
from pathlib import Path

from ovlab_core.contracts import TaskContext
from ovlab_metrics import MetricEvaluator, canonical_config
from ovlab_metrics.execution import aggregate_task_metrics

from .artifacts.codec import TraceCodec
from .artifacts.filesystem import _decode_metric, _metric
from .inspection import verify_run


class MetricRecomputationError(RuntimeError):
    """Stored methods/config or trace/results cannot be replayed consistently."""


def recompute_run_metrics(value, *, registry=None, configurations=None):
    """Compare episode and task results without discovering installed defaults.

    Orchestration supplies exact recorded implementations and decoded configs.
    Run-scoped outputs require a subsequent canonical storage contract.
    """
    path = Path(value).expanduser().resolve()
    verify_run(path)
    if registry is None:
        raise MetricRecomputationError("metric replay requires explicitly supplied recorded implementations")
    try:
        plan = json.loads((path / "plan.json").read_text())
        enabled = tuple(plan["enabled_metric_ids"])
        registry.ordered_ids(enabled)
        configs = dict(configurations or {})
        for metric_id in enabled:
            configs.setdefault(metric_id, registry.resolve(metric_id).default_config)
            recorded = plan.get("metric_configurations", {}).get(metric_id)
            if recorded is not None and canonical_config(configs[metric_id]) != recorded:
                raise ValueError(f"configuration mismatch for {metric_id}")
        connection = json.loads((path / "connection.json").read_text())
        contexts = connection.get("metadata", {}).get("metric_task_contexts", {})
    except Exception as exc:
        raise MetricRecomputationError("stored metric plan/configuration is incompatible with replay methods") from exc
    evaluator, codec = MetricEvaluator(registry), TraceCodec()
    comparisons, task_comparisons = [], []
    for task_path in sorted(path.glob("tasks/*")):
        if not task_path.is_dir():
            continue
        episode_results, first_trace = [], None
        for episode in sorted(task_path.glob("episodes/*")):
            try:
                trace = codec.decode(episode)
                first_trace = first_trace or trace
                recorded = tuple(_decode_metric(item) for item in json.loads(
                    (episode / "metrics.episode.json").read_text()))
                recomputed = evaluator.evaluate(trace, configs, metric_ids=enabled)
                episode_results.extend(recomputed)
            except Exception as exc:
                raise MetricRecomputationError(f"metric replay failed for {episode.relative_to(path)}") from exc
            comparisons.append({"episode_path": episode.relative_to(path).as_posix(),
                "agree": recomputed == recorded, "recorded": [_metric(item) for item in recorded],
                "recomputed": [_metric(item) for item in recomputed]})
        try:
            if first_trace is None:
                raise ValueError("task has no recorded episode context")
            episode_context = first_trace.episode_context
            data = contexts.get(str(episode_context.task_id))
            if data is None:
                raise ValueError("canonical task context is missing; exact aggregation replay is unavailable")
            context = TaskContext(episode_context.run_id, episode_context.task_id,
                data["suite_name"], data["task_name"], data["task_index"], data["metadata"])
            recomputed = aggregate_task_metrics(registry, enabled, context, episode_results,
                configs, required_metric_ids=plan["required_metric_ids"])
            recorded = tuple(_decode_metric(item) for item in json.loads(
                (task_path / "metrics.task.json").read_text()))
        except Exception as exc:
            raise MetricRecomputationError(f"task metric replay failed for {task_path.relative_to(path)}") from exc
        task_comparisons.append({"task_path": task_path.relative_to(path).as_posix(),
            "agree": recomputed == recorded, "recorded": [_metric(item) for item in recorded],
            "recomputed": [_metric(item) for item in recomputed]})
    return {"metric_api": "ovlab-metrics/offline@0.2.0", "trace_source": ".",
        "original_trace_modified": False,
        "all_results_agree": all(item["agree"] for item in (*comparisons, *task_comparisons)),
        "episode_count": len(comparisons), "task_count": len(task_comparisons),
        "checked_scopes": ["episode", "task"], "comparisons": comparisons,
        "task_comparisons": task_comparisons}

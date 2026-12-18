"""Presentation compatibility for recorded values; never compute a metric."""
from __future__ import annotations

METRICS = (
    ("task.success", "boolean", ("episode", "task")),
    ("task.success_rate", "ratio", ("task",)),
    ("action.variance", "action_unit_squared", ("episode", "task")),
    ("action.smoothness_1", "action_unit/control_step", ("episode", "task")),
    ("action.smoothness_2", "action_unit/control_step^2", ("episode", "task")),
    ("failure.invalid_prediction_rate", "ratio", ("episode", "task")),
    ("failure.action_modification_rate", "ratio", ("episode", "task")),
    ("failure.repeated_no_op_rate", "ratio", ("episode", "task")),
    ("failure.gripper_flicker_rate", "ratio", ("episode", "task")),
    ("failure.collision_rate", "ratio", ("episode", "task")),
    ("system.inference_latency", "ms", ("episode", "task")),
    ("episode.length", "control_step", ("episode", "task")),
    ("system.control_frequency", "Hz", ("episode", "task")),
)

_REQUIREMENTS = {metric_id: (unit, scopes) for metric_id, unit, scopes in METRICS}

def result_compatibility(metric):
    metric_id = str(metric.get("metric_id", ""))
    requirement = _REQUIREMENTS.get(metric_id)
    version = metric.get("metric_version", metric.get("method_version"))
    scope, unit = metric.get("scope"), metric.get("unit")
    if requirement is None:
        status, reason = "recorded", "Recorded result shown through the generic metric table."
    elif version != "1.0.0" or unit != requirement[0] or scope not in requirement[1]:
        status, reason = "incompatible", "Recorded method version, unit or scope differs from this presentation's declared contract."
    else:
        status, reason = "compatible", None
    return {"metric_id": metric_id, "metric_version": version,
            "metric_config_hash": metric.get("metric_config_hash"),
            "unit": unit, "scope": scope, "status": status, "reason": reason}


def metric_compatibility(results):
    rows = [result_compatibility(result) for result in results]
    seen = {row["metric_id"] for row in rows}
    for metric_id in sorted(set(_REQUIREMENTS) - seen):
        rows.append({"metric_id": metric_id, "status": "unavailable",
                     "reason": "Metric was not selected or no canonical result was recorded."})
    return rows

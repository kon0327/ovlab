"""Control contract; importing it never initializes a numerical runtime."""

from collections.abc import Mapping
import math

from ovlab_metric_sdk.plugin import MetricDefinition, MetricModule, TraceFieldRequirement


class TraceLengthModule(MetricModule):
    def describe(self):
        return MetricDefinition(
            metric_id="example.trace_length",
            method_version="1.0.0",
            display_name="Weighted trace length",
            description="Accepted action count multiplied by an explicit positive weight.",
            scopes=("episode", "task"),
            unit="weighted_control_step",
            trace_fields=(TraceFieldRequirement("executed_actions"),),
            config_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"multiplier": {"type": "number", "exclusiveMinimum": 0}},
            },
        )

    def normalize_config(self, document: Mapping, path: str):
        if not isinstance(document, Mapping) or set(document) - {"multiplier"}:
            raise ValueError(f"{path}: expected only the multiplier setting")
        value = document.get("multiplier", 1.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}.multiplier must be a finite positive number")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{path}.multiplier must be a finite positive number") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path}.multiplier must be a finite positive number")
        return {"multiplier": value}

    def create_runtime(self, config: Mapping):
        from ovlab_metric_sdk.runtime import MetricRuntime
        from .runtime import TraceLengthConfig, TraceLengthMetric

        normalized = self.normalize_config(config, "metric settings")
        return MetricRuntime(TraceLengthMetric(), TraceLengthConfig(**normalized))


plugin = TraceLengthModule()

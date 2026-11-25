"""Small numerical implementation using only the public metric interfaces."""

from dataclasses import dataclass

from ovlab_metrics import (
    EpisodeMetricPlugin,
    MetricDescriptor,
    MetricLevel,
    MetricRequirements,
    MetricResult,
    MetricScope,
    MetricStatus,
    OptimizationDirection,
    TraceField,
    TraceFieldRequirement,
    canonical_config,
    config_hash,
)


@dataclass(frozen=True, slots=True)
class TraceLengthConfig:
    multiplier: float = 1.0


class TraceLengthMetric(EpisodeMetricPlugin):
    descriptor = MetricDescriptor(
        "example.trace_length", "Weighted trace length",
        "Accepted action count multiplied by an explicit positive weight.",
        "1.0.0", MetricLevel.SYSTEM, False, "weighted_control_step",
        OptimizationDirection.NONE, (MetricScope.EPISODE, MetricScope.TASK),
    )
    requirements = MetricRequirements(fields=(TraceFieldRequirement(TraceField.EXECUTED_ACTIONS),))
    default_config = TraceLengthConfig()

    def evaluate(self, trace, config):
        context = trace.episode_context
        count = len(trace.executed_actions)
        return MetricResult(
            self.descriptor.metric_id, self.descriptor.metric_version,
            MetricScope.EPISODE, MetricStatus.AVAILABLE,
            count * config.multiplier, self.descriptor.result_unit, count,
            context.run_id, context.task_id, context.episode_id, None,
            {"accepted_actions": count}, canonical_config(config), config_hash(config),
        )

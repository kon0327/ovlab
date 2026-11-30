"""Abstract episode and task metric plug-in interfaces."""

from abc import ABC, abstractmethod

from .descriptor import MetricDescriptor
from .requirements import MetricRequirements


class EpisodeMetricPlugin(ABC):
    descriptor: MetricDescriptor
    requirements: MetricRequirements = MetricRequirements()
    default_config = None

    @abstractmethod
    def evaluate(self, trace, config): ...

    def evaluate_with_results(self, trace, config, results):
        """Override when this method declares episode result dependencies."""
        if results:
            raise ValueError("metric must implement dependency-aware episode evaluation")
        return self.evaluate(trace, config)


class TaskMetricPlugin(ABC):
    descriptor: MetricDescriptor
    requirements: MetricRequirements = MetricRequirements()
    default_config = None

    @abstractmethod
    def aggregate(self, task_context, episode_results, config): ...

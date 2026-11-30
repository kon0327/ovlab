"""Standard metric implementation errors."""
from ovlab_metrics.errors import MetricUnavailableError


class ActionSequenceError(MetricUnavailableError):
    """Executed actions do not form one valid contiguous sequence."""

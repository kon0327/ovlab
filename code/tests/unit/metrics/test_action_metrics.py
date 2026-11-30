"""Exact action metric formulas and sequence-boundary behavior."""

import pytest

from helpers.metric_traces import synthetic_trace
from ovlab_metrics import MetricEvaluator, MetricRegistry
from helpers.metric_modules import standard_metric
from ovlab_metrics.results import MetricStatus


def evaluate(plugin, trace, config=None):
    registry = MetricRegistry((plugin,))
    configs = None if config is None else {plugin.descriptor.metric_id: config}
    return MetricEvaluator(registry).evaluate(trace, configs)[0]


def test_known_variance_and_smoothness_values() -> None:
    trace = synthetic_trace()
    variance = evaluate(standard_metric("action-variance"), trace)
    smooth_1 = evaluate(standard_metric("action-smoothness-1"), trace)
    smooth_2 = evaluate(standard_metric("action-smoothness-2"), trace)
    assert variance.value == pytest.approx(7 / 9)
    assert variance.diagnostics["per_dimension_variance"] == pytest.approx((14 / 9, 0))
    assert smooth_1.value == pytest.approx(1.5)
    assert smooth_2.value == pytest.approx(1.0)


def test_constant_sequence_is_zero_and_short_sequences_are_insufficient() -> None:
    constant = synthetic_trace(actions=((1, 1), (1, 1), (1, 1)))
    assert evaluate(standard_metric("action-variance"), constant).value == 0
    assert evaluate(standard_metric("action-smoothness-1"), constant).value == 0
    assert evaluate(standard_metric("action-smoothness-2"), constant).value == 0
    short = synthetic_trace(actions=((0, 0),))
    assert evaluate(standard_metric("action-variance"), short).status is MetricStatus.INSUFFICIENT_DATA
    assert evaluate(standard_metric("action-smoothness-2"), synthetic_trace(actions=((0, 0), (1, 0)))).status is MetricStatus.INSUFFICIENT_DATA


def test_requested_and_applied_sources_differ_and_chunks_do_not_leak() -> None:
    trace = synthetic_trace(
        actions=((0, 0), (0, 0), (0, 0)), requested=((0, 0), (1, 0), (3, 0)), horizon=3
    )
    applied = evaluate(standard_metric("action-variance"), trace)
    requested = evaluate(
        standard_metric("action-variance", {"action_source": "requested"}), trace
    )
    assert applied.value == 0
    assert requested.value == pytest.approx(7 / 9)


def test_step_gap_is_explicitly_unavailable() -> None:
    result = evaluate(standard_metric("action-variance"), synthetic_trace(step_indices=(0, 2, 3)))
    assert result.status is MetricStatus.UNAVAILABLE
    assert "gap" in result.reason

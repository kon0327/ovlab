from dataclasses import replace
import json

import numpy as np
import pytest

from ovlab_core.offline_comparison import OfflineComparisonPlan, OfflinePrediction, OfflinePredictions, OfflineSample
from ovlab_metrics_standard.offline_policy import (
    CONTINUOUS_OUTPUT_SCHEMA, TOKEN_OUTPUT_SCHEMA, compare_offline_actions, compare_offline_tokens,
)


def _predictions(schema, first, second):
    keys = tuple(OfflineSample(f"episode-{index}", "sample-0") for index in range(len(first)))
    plan = OfflineComparisonPlan("a" * 64, "holdout", "b" * 64, schema, keys)
    reference = OfflinePredictions(plan.sha256, "c" * 64, tuple(map(OfflinePrediction, keys, first)))
    variant = OfflinePredictions(plan.sha256, "d" * 64, reversed(tuple(map(OfflinePrediction, keys, second))))
    return plan, reference, variant


def _tokens(logits, *, tokens=(0, 1), greedy=(0, 1), truth=(0, 1)):
    return {"teacher_forced_logits": logits, "teacher_tokens": tokens, "greedy_tokens": greedy, "dataset_tokens": truth}


def test_offline_tokens_on_identical_prefixes():
    first = _tokens(np.log([[0.75, 0.25], [0.25, 0.75]]))
    second = _tokens(np.log([[0.25, 0.75], [0.25, 0.75]]), greedy=(1, 1))
    plan, reference, variant = _predictions(TOKEN_OUTPUT_SCHEMA, [first], [second])
    result = compare_offline_tokens(plan, reference, variant)
    assert result["teacher_forced_kl"] == pytest.approx((0.75 * np.log(3) + 0.25 * np.log(1/3)) / 2)
    assert result["teacher_forced_top1_agreement"] == result["greedy_agreement"] == 0.5
    assert result["reference_greedy_dataset_agreement"] == 1
    assert result["variant_greedy_dataset_agreement"] == 0.5
    assert compare_offline_tokens(plan, reference, reference)["teacher_forced_kl"] == 0
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_offline_tokens_reject_unmatched_inputs():
    logits = [[1.0, 2.0], [1.0, 2.0]]
    first = _tokens(logits)
    plan, reference, variant = _predictions(TOKEN_OUTPUT_SCHEMA, [first], [_tokens(logits, tokens=(1, 1))])
    with pytest.raises(ValueError, match="identical vocabulary, positions and teacher-forced tokens"):
        compare_offline_tokens(plan, reference, variant)
    changed = replace(variant, predictions=(OfflinePrediction(plan.samples[0], _tokens(logits, truth=None)),))
    with pytest.raises(ValueError, match="identical dataset tokens"):
        compare_offline_tokens(plan, reference, changed)
    with pytest.raises(ValueError, match="output schema"):
        compare_offline_actions(plan, reference, variant)


def test_offline_actions_align_by_sample_and_validate_shapes():
    plan, reference, variant = _predictions(CONTINUOUS_OUTPUT_SCHEMA, [[0.0, 2.0], [1.0, 3.0]], [[0.0, 0.0], [1.0, 3.0]])
    result = compare_offline_actions(plan, reference, variant)
    assert result["action_value_count"] == 4
    assert result["mae"] == 0.5
    assert result["rmse"] == 1.0
    assert result["relative_l2"] == pytest.approx((4 / 14) ** 0.5)
    changed = replace(variant, predictions=(OfflinePrediction(plan.samples[0], [[0.0, 0.0]]), variant.predictions[0]))
    with pytest.raises(ValueError, match="equal vector or chunk shapes"):
        compare_offline_actions(plan, reference, changed)


def test_offline_action_aggregation_rejects_nonfinite_results():
    inputs = [[1e154], [1e154]]
    plan, reference, variant = _predictions(CONTINUOUS_OUTPUT_SCHEMA, inputs, [[0.0], [0.0]])
    with pytest.raises(ValueError, match="outside the finite numeric range"):
        compare_offline_actions(plan, reference, variant)

from dataclasses import replace
import json

import numpy as np
import pytest

from ovlab_core.offline_comparison import OfflineComparisonPlan, OfflinePrediction, OfflinePredictions, OfflineSample
from ovlab_metrics_standard.offline_policy import (
    CONTINUOUS_OUTPUT_SCHEMA, MASKED_CHUNK_OUTPUT_SCHEMA, TOKEN_OUTPUT_SCHEMA,
    compare_offline_actions, compare_offline_chunks, compare_offline_tokens,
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


def _chunk(actions=((1, 2), (3, 4)), mask=(True, False), labels=None):
    return {"actions": actions, "valid_mask": mask, "dataset_actions": labels}


def test_chunk_errors_pool_valid_scalars_and_match_labels_by_id():
    first = [_chunk([[1, 2], [3, 4]], [True, True], [[1, 2], [3, 4]]),
             _chunk([[1, 2], [1e200, 1e200]], [True, False], [[0, 0], [1, 1]])]
    second = [_chunk([[1, 4], [3, 4]], [True, True], [[1, 2], [3, 4]]),
              _chunk([[0, 0], [-1e200, -1e200]], [True, False], [[0, 0], [2, 2]])]
    plan, ref, var = _predictions(MASKED_CHUNK_OUTPUT_SCHEMA, first, second)
    result = compare_offline_actions(plan, ref, var)
    assert result == compare_offline_chunks(plan, ref, var)
    assert result["method_id"] == "offline.masked_action_chunks/v1"
    assert result["plan_sha256"] == plan.sha256
    assert result["sample_count"] == result["episode_count"] == 2
    assert result["split"] == "holdout"
    assert result["horizon"] == result["action_dimension"] == 2
    assert (result["valid_step_count"], result["padded_step_count"], result["step_coverage"]) == (3, 1, .75)
    assert result["action_value_count"] == 6
    assert result["mae"] == pytest.approx(5 / 6)
    assert result["rmse"] == pytest.approx((9 / 6) ** .5)
    assert result["relative_l2"] == pytest.approx((9 / 35) ** .5)
    assert result["reference_dataset_mae"] == pytest.approx(3 / 6)
    assert result["reference_dataset_rmse"] == pytest.approx((5 / 6) ** .5)
    assert result["variant_dataset_mae"] == pytest.approx(2 / 6)
    assert result["variant_dataset_rmse"] == pytest.approx((4 / 6) ** .5)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_chunks_without_truth_or_reference_norm_keep_missing_metrics_explicit():
    samples = (OfflineSample("episode", "0"), OfflineSample("episode", "1"))
    plan = OfflineComparisonPlan("a" * 64, "test", "b" * 64, MASKED_CHUNK_OUTPUT_SCHEMA, samples)
    ref = OfflinePredictions(plan.sha256, "c" * 64, (OfflinePrediction(s, _chunk([[0, 0], [9, 9]])) for s in samples))
    var = OfflinePredictions(plan.sha256, "d" * 64, (OfflinePrediction(s, _chunk()) for s in samples))
    result = compare_offline_chunks(plan, ref, var)
    assert result["episode_count"] == 1 and result["sample_count"] == 2
    assert result["split"] == "test"
    assert result["relative_l2"] is None and result["mae"] == 1.5
    for role in ("reference", "variant"):
        assert result[role + "_dataset_mae"] is None
        assert result[role + "_dataset_rmse"] is None
        assert role + "_resources" not in result


@pytest.mark.parametrize("bad, error", [
    ({"actions": [[1.0]]}, "valid_mask"),
    (_chunk(mask=[1, 0]), "boolean"),
    (_chunk(mask=[False, False]), "valid step"),
    (_chunk(mask=[True]), "flag per step"),
    (_chunk(mask=[[True], [False]]), "flag per step"),
    (_chunk(mask=[True, True]), "identical valid masks"),
    (_chunk(actions=[0, 1]), "shape"),
    (_chunk(actions=[[1], [2]]), "common chunk shape"),
    (_chunk(actions=[[float("nan"), 1], [2, 3]]), "finite"),
    (_chunk(actions=[[1e200, 1], [2, 3]]), "finite numeric range"),
    (_chunk(labels=[[1], [2]]), "dataset actions must match"),
    (_chunk(labels=[[1, 2], [3, 4]]), "identical dataset actions"),
])
def test_masked_chunk_comparison_rejects_malformed_or_mismatched_values(bad, error):
    with pytest.raises(ValueError, match=error):
        compare_offline_chunks(*_predictions(MASKED_CHUNK_OUTPUT_SCHEMA, [_chunk()], [bad]))


def test_chunk_geometry_and_dataset_coverage_cannot_drift_between_samples():
    for value, error in ((_chunk([[1], [2]]), "common chunk shape"),
                         (_chunk(labels=[[1, 2], [3, 4]]), "complete sample coverage")):
        rows = [_chunk(), value]
        with pytest.raises(ValueError, match=error):
            compare_offline_chunks(*_predictions(MASKED_CHUNK_OUTPUT_SCHEMA, rows, rows))
    with pytest.raises(ValueError, match="identical dataset actions"):
        compare_offline_chunks(*_predictions(MASKED_CHUNK_OUTPUT_SCHEMA,
            [_chunk(labels=[[1, 2], [3, 4]])], [_chunk(labels=[[1, 3], [3, 4]])]))


@pytest.mark.parametrize("schema, compare, value", [
    (TOKEN_OUTPUT_SCHEMA, compare_offline_tokens, _tokens([[0, 1], [1, 0]])),
    (CONTINUOUS_OUTPUT_SCHEMA, compare_offline_actions, [1, 2]),
    (MASKED_CHUNK_OUTPUT_SCHEMA, compare_offline_chunks, _chunk()),
])
def test_offline_measured_resources_follow_each_policy(schema, compare, value):
    plan, ref, var = _predictions(schema, [value], [value])
    fields = {"elapsed_ns": 123, "sample_count": 1, "device": "cpu", "peak_allocated_bytes": None}
    ref = replace(ref, resources=fields)
    var = replace(var, resources={**fields, "elapsed_ns": 234})
    result = compare(plan, ref, var)
    assert result["reference_resources"]["elapsed_ns"] == 123
    assert result["variant_resources"]["elapsed_ns"] == 234
    assert json.loads(json.dumps(result, allow_nan=False)) == result

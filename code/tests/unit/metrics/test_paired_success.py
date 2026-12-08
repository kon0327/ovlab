from dataclasses import replace
import json

import pytest

from ovlab_metrics_standard.paired_success import EpisodeOutcome, compare_paired_success


def _outcomes(task_id, successes):
    return [EpisodeOutcome(task_id, index, 100 + index, f"state-{index}", success)
            for index, success in enumerate(successes)]


def _compare(reference, variant, **overrides):
    reference = tuple(reference)
    settings = {
        "reference_run_id": "ref-run",
        "variant_run_id": "variant-run",
        "reference_benchmark_plan_id": "benchmark-plan",
        "variant_benchmark_plan_id": "benchmark-plan",
        "expected_pairs": [(row.task_id, row.rollout_index) for row in reference],
        "bootstrap_replicates": 2_000,
        "bootstrap_seed": 13,
        **overrides,
    }
    return compare_paired_success(reference, variant, **settings)


def test_counts_rates_and_mcnemar():
    reference = _outcomes("task", [True] * 2 + [False] * 8 + [True, False])
    variant = _outcomes("task", [False] * 2 + [True] * 8 + [True, False])
    result = _compare(reference, variant)
    assert result["pair_count"] == 12
    assert result["both_success"] == result["both_failure"] == 1
    assert result["reference_only"] == 2
    assert result["variant_only"] == 8
    assert result["discordant_pairs"] == 10
    assert result["reference_success_rate"] == 3 / 12
    assert result["variant_success_rate"] == 9 / 12
    assert result["delta_success_rate"] == 0.5
    assert result["mcnemar_exact_p_value"] == 0.109375
    low, high = result["bootstrap"]["delta_success_rate_interval"]
    assert low < result["delta_success_rate"] < high
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_stratified_interval_preserves_task_size_and_is_order_independent():
    reference = _outcomes("large", [False] * 3) + _outcomes("small", [True])
    variant = _outcomes("large", [True] * 3) + _outcomes("small", [False])
    result = _compare(reference, variant)
    assert result == _compare(reversed(reference), reversed(variant))
    assert result["pair_counts_by_task"] == {"large": 3, "small": 1}
    assert result["delta_success_rate"] == 0.5
    assert result["bootstrap"]["delta_success_rate_interval"] == [0.5, 0.5]


def test_no_discordance_gives_unit_p_value_and_zero_interval():
    outcomes = _outcomes("task", [True, False])
    result = _compare(outcomes, outcomes)
    assert result["mcnemar_exact_p_value"] == 1
    assert result["bootstrap"]["delta_success_rate_interval"] == [0, 0]


def test_full_discordance_with_unequal_categories():
    reference = _outcomes("task", [True] * 4 + [False])
    variant = _outcomes("task", [False] * 4 + [True])
    result = _compare(reference, variant)
    assert result["delta_success_rate"] == -0.6
    assert result["mcnemar_exact_p_value"] == 0.375


def test_pair_coverage_duplicates_and_plan_mismatch_are_rejected():
    outcomes = _outcomes("task", [True, False])
    with pytest.raises(ValueError, match="1 missing in variant"):
        _compare(outcomes, outcomes[:1])
    with pytest.raises(ValueError, match="duplicate variant pair"):
        _compare(outcomes, outcomes + outcomes[:1])
    with pytest.raises(ValueError, match="identical benchmark plan IDs"):
        _compare(outcomes, outcomes, variant_benchmark_plan_id="other-benchmark-plan")
    with pytest.raises(ValueError, match="at least one pair"):
        _compare([], [])
    with pytest.raises(ValueError, match="planned roster"):
        _compare(outcomes[:1], outcomes[:1], expected_pairs=[("task", 0), ("task", 1)])


@pytest.mark.parametrize("change", [{"initial_state_id": "other"}, {"episode_seed": 99}])
def test_pair_reset_identity_is_required(change):
    outcomes = _outcomes("task", [True, False])
    with pytest.raises(ValueError, match="reset identity differs"):
        _compare(outcomes, [outcomes[0], replace(outcomes[1], **change)])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"success": 0}, "boolean outcome"),
        ({"initial_state_id": ""}, "initial state ID"),
        ({"episode_seed": -1}, "episode seed"),
        ({"rollout_index": True}, "rollout index"),
    ],
)
def test_invalid_outcome_values_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        replace(_outcomes("task", [True])[0], **change)

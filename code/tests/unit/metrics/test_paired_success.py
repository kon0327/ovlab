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


def test_paired_wald_matches_archived_500_pair_comparison_and_strict_boundary():
    # Archived LIBERO-10 counts include 387 successes and 37 failures in common.
    left = _outcomes("task", [True] * 426 + [False] * 74)
    right = _outcomes("task", [True] * 387 + [False] * 39 + [True] * 37 + [False] * 37)
    plain = _compare(left, right)
    result = _compare(left, right, noninferiority_margin=.05)
    ni = result.pop("noninferiority")
    assert result == plain and "noninferiority" not in plain
    assert (result["reference_only"], result["variant_only"]) == (39, 37)
    assert result["delta_success_rate"] == -.004
    assert ni["delta_success_rate_interval"] == [-0.03817196905067076, 0.030171969050670756]
    assert ni["noninferior"] is True and ni["critical_value"] == 1.96
    edge = _compare(left, right, noninferiority_margin=-ni["delta_success_rate_interval"][0])
    assert edge["noninferiority"]["noninferior"] is False
    reverse = _compare(right, left, noninferiority_margin=.05, confidence_level=.90)
    assert reverse["delta_success_rate"] == .004
    assert reverse["noninferiority"]["critical_value"] == pytest.approx(1.64485362695)


@pytest.mark.parametrize("a,b", [(True, True), (False, False), (False, True), (True, False)])
def test_constant_pair_difference_has_no_wald_verdict(a, b):
    result = _compare(_outcomes("task", [a, a]), _outcomes("task", [b, b]), noninferiority_margin=.05)
    ni = result["noninferiority"]
    assert ni["status"] == "insufficient_data" and ni["noninferior"] is None
    assert ni["delta_success_rate_interval"] == [b - a, b - a]
    assert ni["lower_bound_exceeds_negative_margin"] == (b - a > -.05)


@pytest.mark.parametrize("margin", [True, 0, -.01, 1, 5, "0.05", float("inf"), float("nan")])
def test_paired_wald_rejects_invalid_margins(margin):
    with pytest.raises(ValueError, match="noninferiority_margin"):
        _compare(_outcomes("task", [True]), _outcomes("task", [False]), noninferiority_margin=margin)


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


def _design(**overrides):
    return {"target_delta": .05, "power": .8, "alpha": .05, **overrides}


def test_provider_pilot_distinguishes_precision_from_power_and_preserves_task_mix():
    from dataclasses import asdict
    from ovlab_metrics_standard.plugin import task_success

    left = _outcomes("a", [False] * 25) + _outcomes("b", [True] * 75)
    right = _outcomes("a", [True] * 8 + [False] * 17) + _outcomes("b", [False] * 24 + [True] * 51)

    def inputs(run, rows):
        return {"run_id": run, "benchmark_plan_id": "benchmark-plan", "outcomes": [asdict(r) for r in rows]}

    result = task_success.compare_paired_success(
        inputs("ref-run", left), inputs("variant-run", right),
        expected_pairs=[(r.task_id, r.rollout_index) for r in left],
        settings={"sample_size": _design(), "bootstrap_seed": 13, "bootstrap_replicates": 2000},
    )
    plan = result.pop("sample_size")
    assert result == _compare(left, right)
    assert plan["status"] == "estimated" and plan["reason"] is None
    assert plan["pilot_pairs"] == 100 and plan["pilot_discordant_pairs"] == 32
    assert plan["discordance_rate"] == .32 and plan["precision_half_width"] == .05
    # q=.32, z(0.975)=1.95996, z(.8)=.84162 give 491.71 and 1002.30.
    assert plan["precision_pairs"] == 492
    assert plan["precision_pairs_by_task"] == {"a": 123, "b": 369}
    assert plan["power_pairs"] == plan["recommended_pairs"] == 1004
    assert plan["recommended_pairs_by_task"] == {"a": 251, "b": 753}
    assert json.loads(json.dumps(plan, allow_nan=False)) == plan
    swapped = _compare(reversed(right), reversed(left), sample_size=_design(), bootstrap_seed=99)
    assert plan == swapped["sample_size"]


def test_planning_uses_target_magnitude_and_rejects_impossible_exact_test_sizes():
    left = _outcomes("a", [False] * 100)
    right = _outcomes("a", [True] * 35 + [False] * 65)
    plan = _compare(left, right, sample_size=_design(target_delta=.15))["sample_size"]
    assert plan["power_pairs"] == 120
    assert plan["precision_pairs"] == 60
    assert _compare(left, right, sample_size=_design(target_delta=.15, power=.9))["sample_size"]["power_pairs"] > 120
    assert _compare(left, right, sample_size=_design(target_delta=.15, alpha=.01))["sample_size"]["power_pairs"] > 120
    reverse_all = _outcomes("a", [True] * 100)
    plan = _compare(left, reverse_all, sample_size=_design(target_delta=.99))["sample_size"]
    assert plan["recommended_pairs"] == 6
    boundary = _design(target_delta=.99, alpha=.031249999999999997)
    assert _compare(left, reverse_all, sample_size=boundary)["sample_size"]["recommended_pairs"] == 7


def test_precision_and_power_for_ten_equally_weighted_tasks():
    left, right = [], []
    for task in range(10):
        left.extend(_outcomes(str(task), [False] * 25))
        right.extend(_outcomes(str(task), [True] * 8 + [False] * 17))
    plan = _compare(left, right, sample_size=_design())["sample_size"]
    assert plan["precision_pairs"] == 500
    assert plan["recommended_pairs"] == 1010
    assert set(plan["recommended_pairs_by_task"].values()) == {101}


@pytest.mark.parametrize("discordant,reason", [(0, "no_discordant_pairs"), (1, "discordance_below_target")])
def test_uninformative_pilot_cannot_recommend_followup(discordant, reason):
    left = _outcomes("a", [False] * 100)
    right = _outcomes("a", [True] * discordant + [False] * (100 - discordant))
    plan = _compare(left, right, sample_size=_design())["sample_size"]
    assert plan["status"] == "insufficient_data" and plan["reason"] == reason
    assert plan["power_pairs"] is plan["recommended_pairs"] is plan["recommended_pairs_by_task"] is None
    assert plan["precision_pairs"] == (16 if discordant else None)


@pytest.mark.parametrize("settings", [
    {}, [], _design(other=.1), _design(target_delta=0), _design(target_delta=1),
    _design(target_delta=True), _design(target_delta=1e-300), _design(target_delta=float("nan")),
    _design(power=.5), _design(power=.8, alpha=.9), _design(power=float("inf")), _design(alpha="0.05"),
    _design(alpha=5e-324), _design(alpha=False), _design(alpha=1),
])
def test_sample_size_rejects_invalid_design(settings):
    with pytest.raises(ValueError, match="sample_size"):
        _compare(_outcomes("task", [True]), _outcomes("task", [False]), sample_size=settings)

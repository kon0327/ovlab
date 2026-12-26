"""Paired comparison of authoritative successes from two verified runs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np


def _validate_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a non-empty ID without surrounding whitespace")


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    """One eligible outcome and its policy-independent reset identity."""

    task_id: str
    rollout_index: int
    episode_seed: int
    initial_state_id: str
    success: bool

    def __post_init__(self) -> None:
        _validate_id(self.task_id, "task ID")
        _validate_id(self.initial_state_id, "initial state ID")
        if type(self.rollout_index) is not int or self.rollout_index < 0:
            raise ValueError("rollout index must be a non-negative integer")
        if type(self.episode_seed) is not int or self.episode_seed < 0:
            raise ValueError("episode seed must be a non-negative integer")
        if type(self.success) is not bool:
            raise ValueError("success must be an authoritative boolean outcome")


def _index(outcomes: Iterable[EpisodeOutcome], label: str) -> dict[tuple[str, int], EpisodeOutcome]:
    indexed = {}
    for outcome in outcomes:
        if not isinstance(outcome, EpisodeOutcome):
            raise ValueError(f"{label} outcomes must be EpisodeOutcome records")
        key = (outcome.task_id, outcome.rollout_index)
        if key in indexed:
            raise ValueError(f"duplicate {label} pair for task {key[0]!r}, rollout {key[1]}")
        indexed[key] = outcome
    return indexed


def _exact_mcnemar(reference_only: int, variant_only: int) -> float:
    """Exact two-sided binomial test conditional on the discordant total."""
    total = reference_only + variant_only
    if abs(reference_only - variant_only) <= 1:
        return 1.0
    combinations = tail = 1
    for count in range(1, min(reference_only, variant_only) + 1):
        combinations = combinations * (total - count + 1) // count
        tail += combinations
    return (2 * tail) / (1 << total)


def _paired_wald(reference_only: int, variant_only: int, pairs: int, confidence: float, margin: float) -> dict:
    """Wald interval for the mean of paired differences in {-1, 0, 1}."""
    if type(margin) not in (int, float) or not 0 < margin < 1:
        raise ValueError("noninferiority_margin must be a fraction strictly between zero and one")
    # Preserve the conventional 1.96 used in the original 95% reports.
    z = 1.96 if confidence == 0.95 else -NormalDist().inv_cdf((1 - confidence) / 2)
    if z <= 0:
        raise ValueError("confidence level is too small for a paired Wald interval")
    net = variant_only - reference_only
    variance = (variant_only + reference_only - net**2 / pairs) / (pairs * pairs)
    half_width = z * math.sqrt(max(0.0, variance))
    low, high = net / pairs - half_width, net / pairs + half_width
    exceeds = low > -margin
    return {
        "method_id": "task.paired_success.paired_wald",
        "method_version": "1.0.0",
        "margin": margin,
        "confidence_level": confidence,
        "critical_value": z,
        "delta_success_rate_interval": [low, high],
        "lower_bound_exceeds_negative_margin": exceeds,
        "status": "estimated" if variance > 0 else "insufficient_data",
        "noninferior": exceeds if variance > 0 else None,
    }


def _bootstrap_interval(
    strata: Iterable[Counter[tuple[bool, bool]]],
    pairs: int,
    confidence_level: float,
    replicates: int,
    seed: int,
) -> list[float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    sample_deltas = np.zeros(replicates, dtype=np.int64)
    for counts in strata:
        size = sum(counts.values())
        # A resample depends only on the count in each of the three delta categories.
        probabilities = [
            counts[True, False] / size,
            counts[False, True] / size,
            (counts[True, True] + counts[False, False]) / size,
        ]
        samples = rng.multinomial(size, probabilities, replicates)
        sample_deltas += samples[:, 1] - samples[:, 0]
    tail = (1 - confidence_level) / 2
    limits = np.quantile(sample_deltas / pairs, [tail, 1 - tail], method="linear")
    return [float(bound) for bound in limits]


def _sample_size(settings: Mapping, task_counts: Mapping[str, int], discordant: int) -> dict:
    """Approximate the size of an independent follow-up at the pilot task mix."""
    keys = {"target_delta", "power", "alpha"}
    if not isinstance(settings, Mapping) or set(settings) != keys:
        raise ValueError("sample_size requires exactly target_delta, power and alpha")
    for key in sorted(keys):
        if type(settings[key]) not in (int, float) or not 0 < settings[key] < 1:
            raise ValueError(f"sample_size {key} must be a fraction strictly between zero and one")
    delta, power, alpha = settings["target_delta"], settings["power"], settings["alpha"]
    if power <= max(0.5, alpha):
        raise ValueError("sample_size power must exceed both 0.5 and alpha")
    if alpha / 2 == 0:
        raise ValueError("sample_size alpha is too small for a two-sided test")

    pairs = sum(task_counts.values())
    q = discordant / pairs
    result = {
        "method_id": "task.paired_success.sample_size",
        "method_version": "1.0.0",
        "approximation": "two_sided_mcnemar_normal",
        "allocation": "pilot_task_proportions",
        "target_delta": delta,
        "power": power,
        "alpha": alpha,
        "precision_half_width": delta,
        "pilot_pairs": pairs,
        "pilot_discordant_pairs": discordant,
        "discordance_rate": q,
        "status": "insufficient_data",
        "reason": "no_discordant_pairs",
        "precision_pairs": None,
        "precision_pairs_by_task": None,
        "power_pairs": None,
        "recommended_pairs": None,
        "recommended_pairs_by_task": None,
    }
    if not discordant:
        return result

    # Round up to entire blocks of the smallest exact pilot task mix.
    divisor = math.gcd(*task_counts.values())
    block_size = pairs // divisor

    def allocate(root_n, minimum=1):
        estimate = root_n * root_n
        if not math.isfinite(estimate) or estimate > 2**53 - block_size:
            raise ValueError("sample_size target_delta requires too many pairs for reliable rounding")
        blocks = (max(minimum, math.ceil(estimate)) + block_size - 1) // block_size
        return blocks * block_size, {task: count // divisor * blocks for task, count in task_counts.items()}

    # The paired difference takes values -1, 0, +1. Its second moment is q
    # and thus bounds its variance even if the future effect is zero.
    normal = NormalDist()
    null_term = -normal.inv_cdf(alpha / 2) * math.sqrt(q)
    precision, precision_by_task = allocate(null_term / delta)
    result.update(precision_pairs=precision, precision_pairs_by_task=precision_by_task)
    if delta > q:
        # A directional difference greater than all discordances is impossible.
        return {**result, "reason": "discordance_below_target"}

    alternative_term = normal.inv_cdf(power) * math.sqrt(q - delta * delta)
    # With n pairs, even complete disagreement in one direction gives a
    # two-sided exact p-value of 2**(1-n). Guard against impossible designs.
    # frexp gives ceil(1 - log2(alpha)) exactly near powers of two.
    minimum = 2 - math.frexp(alpha)[1]
    power_pairs, allocation = allocate((null_term + alternative_term) / delta, minimum)
    return {
        **result,
        "status": "estimated",
        "reason": None,
        "power_pairs": power_pairs,
        "recommended_pairs": max(power_pairs, precision),
        "recommended_pairs_by_task": allocation if power_pairs >= precision else precision_by_task,
    }


def compare_paired_success(
    reference: Iterable[EpisodeOutcome],
    variant: Iterable[EpisodeOutcome],
    *,
    reference_run_id: str,
    variant_run_id: str,
    reference_benchmark_plan_id: str,
    variant_benchmark_plan_id: str,
    expected_pairs: Iterable[tuple[str, int]],
    confidence_level: float = 0.95,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 0,
    noninferiority_margin: float | None = None,
    sample_size: Mapping | None = None,
) -> dict[str, object]:
    """Compare complete, verified run evidence. Rates are fractions and delta is variant minus reference.

    The caller supplies authoritative outcomes and the roster from its verified
    benchmark plan. Plan IDs describe benchmark identity, protocol and the
    intended pair roster independently of policy.
    """
    _validate_id(reference_run_id, "reference run ID")
    _validate_id(variant_run_id, "variant run ID")
    _validate_id(reference_benchmark_plan_id, "reference benchmark plan ID")
    _validate_id(variant_benchmark_plan_id, "variant benchmark plan ID")
    if reference_benchmark_plan_id != variant_benchmark_plan_id:
        raise ValueError("paired comparison requires identical benchmark plan IDs")
    if type(confidence_level) not in (int, float) or not 0 < confidence_level < 1:
        raise ValueError("confidence level must be between zero and one")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 1:
        raise ValueError("bootstrap replicates must be a positive integer")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("bootstrap seed must be a non-negative integer")

    reference_pairs = _index(reference, "reference")
    variant_pairs = _index(variant, "variant")
    if reference_pairs.keys() != variant_pairs.keys():
        missing_reference = len(variant_pairs.keys() - reference_pairs.keys())
        missing_variant = len(reference_pairs.keys() - variant_pairs.keys())
        raise ValueError(
            f"pair coverage differs: {missing_reference} missing in reference, {missing_variant} missing in variant"
        )
    if not reference_pairs:
        raise ValueError("paired comparison requires at least one pair")
    roster = set()
    for key in expected_pairs:
        if not isinstance(key, tuple) or len(key) != 2 or type(key[1]) is not int or key[1] < 0:
            raise ValueError("expected pairs require a task ID and non-negative rollout index")
        _validate_id(key[0], "planned task ID")
        if key in roster:
            raise ValueError("expected pair roster contains a duplicate")
        roster.add(key)
    if reference_pairs.keys() != roster:
        raise ValueError("pair coverage differs from the planned roster")

    strata: dict[str, Counter[tuple[bool, bool]]] = {}
    for key in sorted(reference_pairs):
        left, right = reference_pairs[key], variant_pairs[key]
        if left.episode_seed != right.episode_seed or left.initial_state_id != right.initial_state_id:
            raise ValueError(f"reset identity differs for task {key[0]!r}, rollout {key[1]}")
        counts = strata.setdefault(left.task_id, Counter())
        counts[left.success, right.success] += 1

    totals: Counter[tuple[bool, bool]] = Counter()
    for counts in strata.values():
        totals.update(counts)
    pairs = len(reference_pairs)
    reference_only, variant_only = totals[True, False], totals[False, True]
    both_success = totals[True, True]
    task_counts = {task: sum(counts.values()) for task, counts in strata.items()}
    optional = {}
    if noninferiority_margin is not None:
        optional["noninferiority"] = _paired_wald(
            reference_only, variant_only, pairs, confidence_level, noninferiority_margin
        )
    if sample_size is not None:
        optional["sample_size"] = _sample_size(sample_size, task_counts, reference_only + variant_only)
    return {
        **optional,
        "method_id": "task.paired_success",
        "method_version": "1.0.0",
        "benchmark_plan_id": reference_benchmark_plan_id,
        "reference_run_id": reference_run_id,
        "variant_run_id": variant_run_id,
        "pair_count": pairs,
        "pair_counts_by_task": task_counts,
        "both_success": both_success,
        "both_failure": totals[False, False],
        "reference_only": reference_only,
        "variant_only": variant_only,
        "discordant_pairs": reference_only + variant_only,
        "reference_success_rate": (both_success + reference_only) / pairs,
        "variant_success_rate": (both_success + variant_only) / pairs,
        "delta_success_rate": (variant_only - reference_only) / pairs,
        "mcnemar_exact_p_value": _exact_mcnemar(reference_only, variant_only),
        "bootstrap": {
            "method": "task_stratified_percentile",
            "confidence_level": confidence_level,
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "delta_success_rate_interval": _bootstrap_interval(
                strata.values(), pairs, confidence_level, bootstrap_replicates, bootstrap_seed,
            ),
        },
    }

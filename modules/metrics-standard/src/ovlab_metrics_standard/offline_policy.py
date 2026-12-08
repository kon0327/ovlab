"""Offline metrics over two verified policy prediction sets."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from ovlab_core.offline_comparison import OfflineComparisonPlan, OfflinePredictions, pair_offline_predictions


TOKEN_OUTPUT_SCHEMA = "ovlab.action-token-logits/v1"
CONTINUOUS_OUTPUT_SCHEMA = "continuous-actions/v1"


def _float_array(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not array.size:
        raise ValueError(f"{label} must contain real numeric values")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain finite values")
    return array


def _token_vector(value, count, vocab_size, label):
    tokens = np.asarray(value)
    if tokens.dtype.kind not in "iu" or tokens.shape != (count,) or np.any(tokens < 0) or np.any(tokens >= vocab_size):
        raise ValueError(f"{label} must contain one in-vocabulary token per action position")
    return tokens


def _token_output(value):
    if not isinstance(value, Mapping) or not {"teacher_forced_logits", "teacher_tokens", "greedy_tokens"} <= value.keys():
        raise ValueError("token predictions require teacher-forced logits and tokens, plus greedy tokens")
    logits = _float_array(value["teacher_forced_logits"], "teacher-forced logits")
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("teacher-forced logits require action-position and vocabulary dimensions")
    count, vocab_size = logits.shape
    labels = _token_vector(value["teacher_tokens"], count, vocab_size, "teacher-forced tokens")
    greedy = _token_vector(value["greedy_tokens"], count, vocab_size, "greedy tokens")
    truth = (_token_vector(value["dataset_tokens"], count, vocab_size, "dataset tokens")
             if value.get("dataset_tokens") is not None else None)
    return logits, labels, greedy, truth


def _log_probabilities(logits):
    centered = logits - logits.max(axis=1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))


def _pairs(plan, reference, variant, required_schema):
    if plan.output_schema != required_schema:
        raise ValueError(f"offline metric requires the {required_schema} output schema")
    return pair_offline_predictions(plan, reference, variant)


def _identity(plan, reference, variant):
    return {
        "plan_sha256": plan.sha256,
        "reference_policy_sha256": reference.policy_sha256,
        "variant_policy_sha256": variant.policy_sha256,
        "sample_count": len(plan.samples),
    }


def compare_offline_tokens(plan: OfflineComparisonPlan, reference: OfflinePredictions,
                           variant: OfflinePredictions) -> dict:
    """Measure KL(reference ‖ variant) and token agreement on identical prefixes.

    All rates pool action positions. Dataset agreement is emitted when both
    policies carry identical dataset tokens for every sample.
    """
    rows = _pairs(plan, reference, variant, TOKEN_OUTPUT_SCHEMA)
    token_count = top1 = greedy_agreement = reference_truth = variant_truth = with_truth = 0
    kl_sum = 0.0
    with np.errstate(over="raise", invalid="raise"):
        for _, left, right in rows:
            logits_ref, labels_ref, greedy_ref, truth_ref = _token_output(left)
            logits_var, labels_var, greedy_var, truth_var = _token_output(right)
            if logits_ref.shape != logits_var.shape or not np.array_equal(labels_ref, labels_var):
                raise ValueError("offline token comparison requires identical vocabulary, positions and teacher-forced tokens")
            if not np.array_equal(truth_ref, truth_var):
                raise ValueError("offline token comparison requires identical dataset tokens")
            log_ref, log_var = _log_probabilities(logits_ref), _log_probabilities(logits_var)
            kl = np.sum(np.exp(log_ref) * (log_ref - log_var), axis=1)
            kl_sum += float(np.maximum(kl, 0).sum())
            token_count += len(labels_ref)
            top1 += int(np.count_nonzero(logits_ref.argmax(axis=1) == logits_var.argmax(axis=1)))
            greedy_agreement += int(np.count_nonzero(greedy_ref == greedy_var))
            if truth_ref is not None:
                with_truth += len(truth_ref)
                reference_truth += int(np.count_nonzero(greedy_ref == truth_ref))
                variant_truth += int(np.count_nonzero(greedy_var == truth_ref))
    if with_truth not in {0, token_count}:
        raise ValueError("offline dataset tokens must have complete sample coverage")
    if not math.isfinite(kl_sum):
        raise ValueError("offline KL aggregation is outside the finite numeric range")
    return {
        **_identity(plan, reference, variant), "method_id": "offline.token_agreement/v1",
        "action_token_count": token_count, "teacher_forced_kl": kl_sum / token_count,
        "teacher_forced_top1_agreement": top1 / token_count, "greedy_agreement": greedy_agreement / token_count,
        "reference_greedy_dataset_agreement": reference_truth / token_count if with_truth else None,
        "variant_greedy_dataset_agreement": variant_truth / token_count if with_truth else None,
    }


def compare_offline_actions(plan: OfflineComparisonPlan, reference: OfflinePredictions,
                            variant: OfflinePredictions) -> dict:
    """Compare continuous action vectors or chunks in a shared action space."""
    rows = _pairs(plan, reference, variant, CONTINUOUS_OUTPUT_SCHEMA)
    count = 0
    absolute, squares, reference_squares = 0.0, 0.0, 0.0
    with np.errstate(over="raise", invalid="raise"):
        for _, left, right in rows:
            first, second = _float_array(left, "reference actions"), _float_array(right, "variant actions")
            if first.ndim not in {1, 2} or first.shape != second.shape:
                raise ValueError("offline action comparison requires equal vector or chunk shapes")
            delta = second - first
            count += delta.size
            absolute += float(np.abs(delta).sum())
            squares += float(np.square(delta).sum())
            reference_squares += float(np.square(first).sum())
    if not all(map(math.isfinite, (absolute, squares, reference_squares))):
        raise ValueError("offline action aggregation is outside the finite numeric range")
    relative_l2 = math.sqrt(squares) / math.sqrt(reference_squares) if reference_squares else None
    if relative_l2 is not None and not math.isfinite(relative_l2):
        raise ValueError("offline relative L2 is outside the finite numeric range")
    return {
        **_identity(plan, reference, variant), "method_id": "offline.continuous_actions/v1",
        "action_value_count": count, "mae": absolute / count, "rmse": (squares / count) ** 0.5,
        "relative_l2": relative_l2,
    }

from dataclasses import replace

import pytest

from ovlab_core.offline_comparison import (
    OfflineComparisonPlan, OfflinePrediction, OfflinePredictions, OfflineSample, pair_offline_predictions,
)


def test_offline_predictions_require_exact_sample_coverage_and_pipeline_identity():
    first = OfflineSample("episode-1", "sample-0")
    second = OfflineSample("episode-2", "sample-0")
    plan = OfflineComparisonPlan("a" * 64, "holdout", "b" * 64, "continuous-actions/v1", (first, second))
    reference = OfflinePredictions(plan.sha256, "c" * 64, (OfflinePrediction(first, [1]), OfflinePrediction(second, [3])))
    variant = OfflinePredictions(plan.sha256, "d" * 64, (OfflinePrediction(second, [4]), OfflinePrediction(first, [2])))
    assert pair_offline_predictions(plan, reference, variant) == ((first, [1], [2]), (second, [3], [4]))
    for changed in (replace(plan, split="training"), replace(plan, preprocessing_sha256="e" * 64),
                    replace(plan, output_schema="token-logits/v1")):
        with pytest.raises(ValueError, match="different offline comparison plan"):
            pair_offline_predictions(changed, reference, variant)
    with pytest.raises(ValueError, match="duplicate sample"):
        pair_offline_predictions(plan, reference, replace(variant, predictions=variant.predictions + variant.predictions))
    with pytest.raises(ValueError, match="planned sample coverage"):
        pair_offline_predictions(plan, reference, replace(variant, predictions=variant.predictions[:1]))

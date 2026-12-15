"""Model-independent episode selection and train/validation/test isolation."""
import random

import pytest

from ovlab_policy_sdk.episodes import (
    build_episode_manifest, episode_ids, episode_usage, sample_indices,
    validate_holdout, validate_usage, verify_episode_manifest,
)
from ovlab_policy_sdk.training_errors import TrainingProfileError, TrainingRuntimeError
from ovlab_policy_sdk.training_identity import identity


SOURCE = {"prepared_content_digest": "a" * 64, "raw_content_digest": "b" * 64}
RECORDS = [{"id": f"{g}-{i}", "group": g, "frames": 13} for i in range(6) for g in ("A", "B")]
CONFIG = {"seed": 42, "validation_fraction": .1, "test_fraction": .15, "frame_stride": 3,
          "action_normalization": "train-q99"}


def test_order_independent_selection_and_legacy_splits():
    manifest = build_episode_manifest(RECORDS, CONFIG, source_identity=SOURCE)
    assert manifest == build_episode_manifest(reversed(RECORDS), CONFIG, source_identity=SOURCE)
    verify_episode_manifest(manifest)
    assert manifest["counts"] == {"train": {"episodes": 8, "frames": 40},
                                  "validation": {"episodes": 2, "frames": 10},
                                  "test": {"episodes": 2, "frames": 10}}
    split = [set(episode_ids(manifest, key)) for key in ("train", "validation", "test")]
    assert len(set.union(*split)) == sum(map(len, split)) == len(RECORDS)
    legacy = build_episode_manifest(RECORDS, {k: v for k, v in CONFIG.items() if k != "test_fraction"},
                                    source_identity=SOURCE)
    assert "test" not in legacy["counts"] and episode_ids(legacy, "test") == ()
    assert set(episode_ids(legacy, "validation")) == split[1]
    assert set(episode_ids(legacy, "train")) == split[0] | split[2]
    before = random.getstate()
    assert sample_indices(9, 2, seed=7) == [2, 5]
    assert random.getstate() == before
    for args in [(9, 0), (1, 2), (True, 1)]:
        with pytest.raises(ValueError):
            sample_indices(*args, seed=7)


@pytest.mark.parametrize("fraction", [True, 0, -.2, .9, 1., float("nan")])
def test_bad_test_fraction(fraction):
    with pytest.raises(TrainingProfileError, match="test_fraction"):
        build_episode_manifest(RECORDS, dict(CONFIG, test_fraction=fraction), source_identity=SOURCE)


def test_refuse_tiny_groups_and_rehashed_split_swaps():
    with pytest.raises(TrainingRuntimeError, match="at least three"):
        build_episode_manifest(RECORDS[:4], CONFIG, source_identity=SOURCE)
    manifest = build_episode_manifest(RECORDS, CONFIG, source_identity=SOURCE)
    left, right = [next(row for row in manifest["episodes"] if row["split"] == role)
                   for role in ("train", "test")]
    left["split"], right["split"] = right["split"], left["split"]
    del manifest["manifest_id"]
    manifest["manifest_id"] = identity("episode-partition", manifest, 32)
    with pytest.raises(TrainingRuntimeError, match="selection"):
        verify_episode_manifest(manifest)


def test_provenance_matches_raw_or_prepared_content_across_different_partitions():
    manifest = build_episode_manifest(RECORDS, CONFIG, source_identity=SOURCE)
    fit_only, trained = episode_ids(manifest, "train")[:2]
    selected = episode_ids(manifest, "validation")
    usage = episode_usage(manifest, stage="peft", excluded_training_ids=[fit_only])
    for source in (SOURCE, dict(SOURCE, raw_content_digest="c" * 64),
                   dict(SOURCE, prepared_content_digest="c" * 64)):
        for split in ("validation", "test"):
            with pytest.raises(ValueError, match="normalization fit"):
                validate_holdout([fit_only], split=split, usage=usage, **source)
            with pytest.raises(ValueError, match="training"):
                validate_holdout([trained], split=split, usage=usage, **source)
        validate_holdout(selected, split="validation", usage=usage, **source)
        with pytest.raises(ValueError, match="validation"):
            validate_holdout(selected, split="test", usage=usage, **source)
        validate_holdout(episode_ids(manifest, "test"), split="test", usage=usage, **source)
    validate_holdout([trained], split="test", usage=usage, prepared_content_digest="d" * 64,
                     raw_content_digest="e" * 64)
    for invalid in [dict(usage, validation_episode_ids=[trained]), dict(usage, prepared_content_digest=None),
                    dict(usage, training_episode_ids=[trained, trained]), dict(usage, stage="")]:
        with pytest.raises(ValueError):
            validate_usage(invalid)


def test_partition_verification_binds_source_and_plan_with_bridge_metadata():
    manifest = build_episode_manifest(RECORDS, CONFIG, source_identity=dict(SOURCE, reader="fixture"))
    verify_episode_manifest(manifest, expected_partition=CONFIG, expected_source=SOURCE)
    with pytest.raises(TrainingRuntimeError, match="source"):
        verify_episode_manifest(manifest, expected_source=dict(SOURCE, raw_content_digest="c" * 64))
    with pytest.raises(TrainingRuntimeError, match="selection"):
        verify_episode_manifest(manifest, expected_partition=dict(CONFIG, seed=3))

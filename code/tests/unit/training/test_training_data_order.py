import json
import itertools
import random

import pytest

from ovlab_policy_sdk.training_data import TrainingBatchPlan


MANIFEST_SHA256 = "a" * 64


def test_seeded_batches_restore_after_consumption_and_ignore_prefetch():
    plan = TrainingBatchPlan(MANIFEST_SHA256, sample_count=10, batch_size=4, seed=5)
    state = random.getstate()
    initial = plan.start()
    uninterrupted = list(plan.batches(initial))
    assert random.getstate() == state
    assert sorted(index for batch in uninterrupted for index in batch) == list(range(10))
    assert [len(batch) for batch in uninterrupted] == [4, 4, 2]

    prefetched = plan.batches(initial)
    assert list(prefetched) == uninterrupted
    committed = plan.advance(initial, 1)
    resumed_plan = TrainingBatchPlan(MANIFEST_SHA256, sample_count=10, batch_size=4, seed=5)
    resumed = resumed_plan.restore(json.loads(json.dumps(committed.document())))
    assert list(resumed_plan.batches(resumed)) == uninterrupted[1:]
    assert resumed_plan.advance(resumed, 2) == plan.advance(initial, 3)
    next_epoch = plan.advance(initial, 3)
    assert (next_epoch.epoch, next_epoch.batch) == (1, 0)
    assert list(plan.batches(next_epoch)) != uninterrupted


def test_unshuffled_batches_drop_only_the_tail():
    plan = TrainingBatchPlan(MANIFEST_SHA256, sample_count=5, batch_size=2, seed=0, shuffle=False, drop_last=True)
    assert list(plan.batches(plan.start())) == [(0, 1), (2, 3)]
    resumed = plan.advance(plan.start(), 5)
    assert (resumed.epoch, resumed.batch) == (2, 1)
    assert list(plan.batches(resumed)) == [(2, 3)]
    with pytest.raises(ValueError, match="entire dataset"):
        TrainingBatchPlan(MANIFEST_SHA256, sample_count=1, batch_size=2, seed=0, drop_last=True)


def test_cursor_rejects_modified_data_plan_and_out_of_bounds_offsets():
    plan = TrainingBatchPlan(MANIFEST_SHA256, sample_count=4, batch_size=2, seed=7)
    other = TrainingBatchPlan("b" * 64, sample_count=4, batch_size=2, seed=7)
    document = plan.start().document()
    with pytest.raises(ValueError, match="different batch plan"):
        other.restore(document)
    for fields, error in (({"epoch": -1}, "outside"), ({"batch": 2}, "outside"), ({"batch": True}, "fields")):
        with pytest.raises(ValueError, match=error):
            plan.restore({**document, **fields})


@pytest.mark.parametrize("size,batch_size,drop_last", [(32, 8, False), (17, 7, False), (17, 7, True)])
def test_torch_sampler_matches_dataloader_across_epochs_and_resume(size, batch_size, drop_last):
    torch = pytest.importorskip("torch")
    rng = torch.get_rng_state()
    loader = torch.utils.data.DataLoader(
        range(size), batch_size=batch_size, shuffle=True, drop_last=drop_last, num_workers=0,
        generator=torch.Generator().manual_seed(7),
    )
    expected = [tuple(batch.tolist()) for _ in range(4) for batch in loader]
    plan = TrainingBatchPlan(MANIFEST_SHA256, size, batch_size, 7, drop_last=drop_last, sampler="torch-dataloader/v1")
    assert plan.document()["sampler"] == "torch-dataloader/v1"
    assert list(itertools.islice(plan.repeating_batches(plan.start()), len(expected))) == expected
    for offset in range(len(expected)):
        saved = plan.advance(plan.start(), offset)
        cursor = plan.restore(json.loads(json.dumps(saved.document())))
        end = offset + len(loader) - cursor.batch
        assert list(plan.batches(cursor)) == expected[offset:end]
        assert list(itertools.islice(plan.repeating_batches(cursor), len(expected) - offset)) == expected[offset:]
    assert torch.equal(torch.get_rng_state(), rng)


def test_torch_sampler_is_explicit_and_incompatible_with_legacy_cursor():
    legacy = TrainingBatchPlan(MANIFEST_SHA256, 32, 8, 7)
    assert "sampler" not in legacy.document()
    assert next(legacy.batches(legacy.start())) == (12, 15, 23, 13, 20, 31, 26, 18)
    replay = TrainingBatchPlan(MANIFEST_SHA256, 32, 8, 7, sampler="torch-dataloader/v1")
    with pytest.raises(ValueError, match="different batch plan"):
        replay.restore(legacy.start().document())
    with pytest.raises(ValueError, match="sampler"):
        TrainingBatchPlan(MANIFEST_SHA256, 32, 8, 7, sampler="torch-dataloader/v2")
    with pytest.raises(ValueError, match="seed"):
        TrainingBatchPlan(MANIFEST_SHA256, 32, 8, 2**64, sampler="torch-dataloader/v1")

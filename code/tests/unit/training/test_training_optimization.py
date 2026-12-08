import pytest

from ovlab_policy_sdk.training_optimization import LearningRateSchedule, clip_training_gradients


def test_learning_rate_default_and_cosine_warmup_boundaries():
    assert [LearningRateSchedule(6).factor(n) for n in range(1, 7)] == [1.0] * 6
    cosine = LearningRateSchedule(6, schedule="cosine", warmup_steps=2, min_lr_ratio=0.1)
    assert cosine.factor(1) == 0.5
    assert cosine.factor(2) == 1.0
    assert cosine.factor(4) == pytest.approx(0.55)
    assert cosine.factor(6) == 0.1
    assert LearningRateSchedule(1, schedule="cosine", warmup_steps=1).factor(1) == 1.0
    with pytest.raises(ValueError, match="optimizer step"):
        cosine.factor(0)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        LearningRateSchedule(6, min_lr_ratio=0.5)


def _parameter(torch, grads):
    parameter = torch.nn.Parameter(torch.zeros(len(grads)))
    parameter.grad = torch.tensor(grads, dtype=parameter.dtype)
    return parameter


def test_joint_clipping_preserves_native_pytorch_and_reports_preclip_norms():
    torch = pytest.importorskip("torch")
    trunk = _parameter(torch, [3, 4])
    task = _parameter(torch, [0.25, 0])
    reference = [_parameter(torch, [3, 4]), _parameter(torch, [0.25, 0])]
    norm = torch.nn.utils.clip_grad_norm_(reference, 1.0)
    result = clip_training_gradients({"trunk": [trunk], "task": [task]})
    assert result.gradient_norm == float(norm)
    assert result.group_norms == {"trunk": 5.0, "task": 0.25}
    assert result.clipped_groups == ("trunk", "task")
    assert torch.equal(trunk.grad, reference[0].grad)
    assert torch.equal(task.grad, reference[1].grad)


def test_group_clipping_does_not_scale_small_groups_or_clip_on_failure():
    torch = pytest.importorskip("torch")
    trunk = _parameter(torch, [3, 4])
    task = _parameter(torch, [0.25, 0])
    result = clip_training_gradients({"trunk": [trunk], "task": [task]}, per_group=True)
    assert result.gradient_norm == pytest.approx((5**2 + 0.25**2) ** 0.5)
    assert result.clipped_groups == ("trunk",)
    assert float(torch.linalg.vector_norm(trunk.grad)) == pytest.approx(1.0)
    assert torch.equal(task.grad, torch.tensor([0.25, 0.0]))

    trunk.grad = torch.tensor([3.0, 4.0])
    task.grad = torch.tensor([float("nan"), 0.0])
    with pytest.raises(RuntimeError, match="nonfinite gradient norm"):
        clip_training_gradients({"trunk": [trunk], "task": [task]}, per_group=True)
    assert torch.equal(trunk.grad, torch.tensor([3.0, 4.0]))

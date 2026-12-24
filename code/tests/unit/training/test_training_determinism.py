import subprocess
import sys

import pytest

from ovlab_policy_sdk.training_determinism import (
    determinism_contract, determinism_environment, torch_determinism,
)
from ovlab_policy_sdk.training_errors import TrainingProfileError, TrainingRuntimeError


STRICT = {"determinism": "strict"}


def test_planning_and_default_execution_are_dependency_free():
    subprocess.run([sys.executable, "-c", """
import sys
from ovlab_policy_sdk.training_determinism import determinism_contract, determinism_environment, torch_determinism
assert determinism_contract({}) is None and determinism_environment({}) == {}
with torch_determinism({}):
    assert determinism_environment({"determinism":"strict"}) == {"CUBLAS_WORKSPACE_CONFIG":":4096:8"}
    assert not {"torch", "numpy", "tensorflow"}.intersection(sys.modules)
"""], check=True)


@pytest.mark.parametrize("value", [None, "warn", "auto", True, [], {}])
def test_unknown_determinism_is_rejected(value):
    with pytest.raises(TrainingProfileError, match="training.determinism"):
        determinism_contract({"determinism": value})


def test_strict_requires_worker_startup_settings(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(TrainingRuntimeError, match="CUBLAS_WORKSPACE_CONFIG"), torch_determinism(STRICT):
        pytest.fail("worker should not have started")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    with pytest.raises(TrainingRuntimeError, match="TF32"), torch_determinism(STRICT):
        pytest.fail("worker should not have started")


def test_partial_activation_rolls_back_if_backend_cannot_be_disabled(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.flash_sdp_enabled()
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", lambda value: None)
    with pytest.raises(TrainingRuntimeError, match="math SDPA"), torch_determinism(STRICT):
        pytest.fail("worker should not have started")
    assert before == (torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.flash_sdp_enabled())


def test_strict_scope_preserves_rng_and_restores_all_settings_after_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    cuda, cudnn = torch.backends.cuda, torch.backends.cudnn

    def flags():
        return (
            torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.get_float32_matmul_precision(), cuda.matmul.allow_tf32,
            cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32,
            cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled(), cuda.math_sdp_enabled(),
            getattr(cuda, "cudnn_sdp_enabled", lambda: False)(),
        )

    original = flags()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_float32_matmul_precision("medium")
        cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32 = True, False, True
        before, rng = flags(), torch.get_rng_state()
        with pytest.raises(RuntimeError, match="interrupted"), torch_determinism(STRICT):
            with torch_determinism(STRICT):
                q = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).requires_grad_()
                torch.nn.functional.scaled_dot_product_attention(q, q, q).sum().backward()
                assert torch.isfinite(q.grad).all()
            assert flags() == (True, False, "highest", False, False, True, False, False, False, True, False)
            raise RuntimeError("interrupted")
        assert flags() == before and torch.equal(torch.get_rng_state(), rng)
    finally:
        torch.use_deterministic_algorithms(original[0], warn_only=original[1])
        torch.set_float32_matmul_precision(original[2])
        cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32 = original[4:7]

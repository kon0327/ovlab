"""An independent indexed trainer using only the optional SDK adapter."""
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ovlab_policy_sdk.training_data import TrainingBatchPlan, TORCH_SAMPLER
from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from ovlab_policy_sdk.training_resume import TrainingPaused, TrainingRecovery, recovery_lock
from ovlab_policy_sdk.training_torch import TorchIndexedRecovery


def test_torch_recovery_import_does_not_load_training_dependencies():
    subprocess.run([sys.executable, "-c", """
import sys
from ovlab_policy_sdk.training_torch import TorchIndexedRecovery
from ovlab_policy_sdk.training_validation import BestValidationWeights
assert not {'torch', 'numpy', 'tensorflow', 'ovlab_openvla_training'}.intersection(sys.modules)
"""], check=True)


def _build(manager=None, *, reverse=False, manifest="a", load_batch=None, track_numpy=True):
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.3))
    model.register_buffer("calls", torch.zeros((), dtype=torch.int64))
    model.register_buffer("temporary", torch.tensor(5), persistent=False)
    parameters = dict(model.named_parameters())
    groups = [{"params": [p], "lr": lr} for p, lr in zip(parameters.values(), (0.03, 0.007))]
    optimizer = torch.optim.AdamW(groups[::-1] if reverse else groups)
    recovery = TorchIndexedRecovery(
        manager, plan=TrainingBatchPlan(manifest * 64, 5, 2, 3, sampler=TORCH_SAMPLER),
        load_batch=load_batch or (lambda ids: torch.tensor([[index, 1.] for index in ids])),
        parameters=parameters, buffers={"calls": model.calls}, optimizer=optimizer,
        accumulation=2, max_steps=4, track_numpy=track_numpy,
    )
    return model, optimizer, recovery


def test_standalone_indexed_torch_recovery(tmp_path):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")

    def train(root, *, pause=False):
        root.mkdir(exist_ok=True)
        (root / "metrics.jsonl").touch()
        with recovery_lock(root):
            manager = TrainingRecovery(root, {"id": "tiny"}, every_steps=3)
            point = manager.restore()
            random.seed(90 if point else 4)
            np.random.seed(91 if point else 5)
            torch.manual_seed(92 if point else 6)
            model, optimizer, session = _build(manager)
            if point:
                assert session.step == 2 and session.batches_consumed == 4
                assert model.calls.item() == 4 and model.temporary.item() == 5
                assert torch.equal(session.evidence["last"], model[0].weight)
            for step in range(session.step + 1, 5):
                optimizer.zero_grad()
                for _ in range(2):
                    batch = session.next_batch() + random.gauss(0, 1) + float(np.random.randn())
                    model.calls.add_(1)
                    model.temporary.add_(1)
                    model(batch).square().mean().backward()
                optimizer.step()
                if pause and step == 2:
                    manager.request_stop()
                session.checkpoint(step, evidence={"last": model[0].weight.detach().clone()})
            return model.state_dict(), optimizer.state_dict(), session.cursor

    baseline, adam, cursor = train(tmp_path / "baseline")
    with pytest.raises(TrainingPaused):
        train(tmp_path / "resume", pause=True)
    actual, restored, position = train(tmp_path / "resume")
    assert cursor == position
    assert all(torch.equal(value, actual[key]) for key, value in baseline.items())
    assert adam["param_groups"] == restored["param_groups"]
    for index, moments in adam["state"].items():
        assert all(torch.equal(v, restored["state"][index][k]) for k, v in moments.items())


def test_failed_batch_and_incomplete_steps_do_not_advance_cursor():
    attempts = []

    def load(ids):
        attempts.append(ids)
        if len(attempts) == 1:
            raise OSError("read failed")
        return ids

    _, _, session = _build(load_batch=load)
    with pytest.raises(OSError):
        session.next_batch()
    assert session.next_batch() == attempts[0]
    with pytest.raises(TrainingRuntimeError, match="optimizer boundary"):
        session.checkpoint(1, evidence={})
    session.next_batch()
    with pytest.raises(TrainingRuntimeError, match="optimizer boundary"):
        session.next_batch()
    session.checkpoint(1, evidence={})
    assert session.batches_consumed == 2 and session.batch_indices == []


@pytest.fixture
def saved(tmp_path):
    (tmp_path / "metrics.jsonl").touch()
    with recovery_lock(tmp_path):
        manager = TrainingRecovery(tmp_path, {}, every_steps=1)
        manager.restore()
        _, _, session = _build(manager, track_numpy=False)
        session.next_batch()
        session.next_batch()
        session.checkpoint(1, evidence={})
        return SimpleNamespace(point=manager.point)


def test_torch_recovery_checks_optimizer_and_data_identity(saved):
    _build(saved, track_numpy=False)
    with pytest.raises(TrainingRuntimeError, match="layout"):
        _build(saved, reverse=True, track_numpy=False)
    with pytest.raises(TrainingRuntimeError, match="different batch plan"):
        _build(saved, manifest="b", track_numpy=False)
    with pytest.raises(TrainingRuntimeError, match="NumPy"):
        _build(saved)


def test_restore_refuses_different_determinism_policy(saved, monkeypatch):
    torch = pytest.importorskip("torch")
    previous = torch.are_deterministic_algorithms_enabled()
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: not previous)
    with pytest.raises(TrainingRuntimeError, match="numerical settings"):
        _build(saved, track_numpy=False)


def test_loaded_blas_identity_uses_only_resident_libraries(monkeypatch):
    import ctypes
    import os
    from types import SimpleNamespace
    from ovlab_policy_sdk.torch_runtime import _loaded_cublaslt_version

    calls = []

    def library(name, *, mode):
        calls.append((name, mode))
        if name != "libcublasLt.so.12":
            raise OSError("not resident")
        return SimpleNamespace(cublasLtGetVersion=lambda: 120103)

    monkeypatch.setattr(os, "RTLD_NOLOAD", 4, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", library)
    assert _loaded_cublaslt_version(None) is None
    assert _loaded_cublaslt_version("12.1") == 120103
    assert _loaded_cublaslt_version("11.8") is None
    assert calls == [("libcublasLt.so.12", 4), ("libcublasLt.so.11", 4)]


@pytest.mark.parametrize("field, message", [
    ("step", "step"), ("cursor", "cursor"), ("buffers", "tensor changed"), ("parameters", "inventory"),
    ("cuda_rng", "CUDA inventory"), ("torch_rng", "RNG"), ("optimizer_layout", "layout"),
    ("numerics", "numerical settings"), ("cublaslt_version", "cublaslt_version"), ("both", "layout"),
])
def test_bad_torch_state_is_rejected_before_weights_are_applied(saved, field, message, monkeypatch):
    torch = pytest.importorskip("torch")
    path = saved.point.path
    state = torch.load(path, map_location="cpu", weights_only=True)
    if field == "both":
        del state["numerics"], state["optimizer_layout"]
    elif field == "cublaslt_version":
        state["numerics"][field] = -1
    elif field == "buffers":
        state[field]["calls"] = torch.zeros(1, dtype=torch.int64)
    elif field == "cursor":
        state[field]["batch"] = 0
    elif field == "cuda_rng":
        state[field].append(torch.empty(0))
    elif field == "torch_rng":
        state[field] = torch.zeros(3, dtype=torch.uint8)
    else:
        del state[field]
    torch.save(state, path)
    _, optimizer, session = _build(track_numpy=False)
    original = {key: p.detach().clone() for key, p in session.parameters.items()}
    monkeypatch.setattr(optimizer, "load_state_dict", lambda _: pytest.fail("optimizer modified before validation"))
    with pytest.raises(TrainingRuntimeError, match=message):
        TorchIndexedRecovery(saved, plan=session.plan, load_batch=tuple, parameters=session.parameters,
                             buffers=session.buffers, optimizer=optimizer, accumulation=2, max_steps=4, track_numpy=False)
    assert all(torch.equal(p, original[key]) for key, p in session.parameters.items())

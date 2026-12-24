"""Opt-in numerical policy for PyTorch trainers. Planning never imports torch."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, ExitStack
import os
from typing import Any

from .training_errors import TrainingProfileError, TrainingRuntimeError


def determinism_contract(training: Mapping[str, object]) -> dict[str, Any] | None:
    """Validate training.determinism and describe the policy for scientific identity."""
    if "determinism" not in training:
        return None
    if training["determinism"] != "strict":
        raise TrainingProfileError("training.determinism must be strict or omitted")
    return {
        "schema_version": "ovlab.torch-determinism/v1",
        "mode": "strict",
        "environment": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        "deterministic_algorithms": True,
        "deterministic_warn_only": False,
        "sdpa": "math",
        "float32_matmul_precision": "highest",
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cudnn_allow_tf32": False,
    }


def determinism_environment(training: Mapping[str, object]) -> dict[str, str]:
    """Set in the worker launcher before any cuBLAS handle is created."""
    contract = determinism_contract(training)
    return dict(contract["environment"]) if contract else {}


@contextmanager
def torch_determinism(training: Mapping[str, object]) -> Iterator[None]:
    """Scope strict execution to one isolated worker, through backward and eval.

    The trainer owns seeding and RNG restore. This scope leaves their order intact.
    """
    contract = determinism_contract(training)
    if contract is None:
        yield
        return
    for key, value in contract["environment"].items():
        if os.environ.get(key) != value:
            raise TrainingRuntimeError(f"strict determinism requires {key}={value} at worker startup")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise TrainingRuntimeError("strict determinism conflicts with TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1")

    import torch

    with ExitStack() as stack:
        stack.callback(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled(),
                       warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(contract["deterministic_algorithms"],
                                           warn_only=contract["deterministic_warn_only"])
        stack.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision(contract["float32_matmul_precision"])
        cudnn = torch.backends.cudnn
        for field in ("benchmark", "deterministic", "allow_tf32"):
            stack.callback(setattr, cudnn, field, getattr(cudnn, field))
            setattr(cudnn, field, contract[f"cudnn_{field}"])
        cuda = torch.backends.cuda
        for backend in ("flash", "mem_efficient", "math", "cudnn"):
            getter = getattr(cuda, f"{backend}_sdp_enabled", None)
            if getter is None and backend == "cudnn":  # PyTorch 2.2
                continue
            setter = getattr(cuda, f"enable_{backend}_sdp", None)
            if getter is None or setter is None:
                raise TrainingRuntimeError(f"strict determinism requires PyTorch controls for {backend} SDPA")
            stack.callback(setter, getter())
            setter(backend == contract["sdpa"])
            if getter() != (backend == contract["sdpa"]):
                raise TrainingRuntimeError(f"could not select math SDPA, check {backend} backend")
        if cuda.matmul.allow_tf32:
            raise TrainingRuntimeError("strict determinism requires TF32 matmul to be disabled")
        yield

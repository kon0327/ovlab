"""Optional PyTorch recovery for indexed training.

The trainer selects live tensors and prepares batches. TrainingRecovery owns
the durable file, metrics boundary, cadence and signal handling. Importing
this module does not load PyTorch or NumPy.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from pathlib import Path
import random
from typing import Any, BinaryIO

from .training_data import TrainingBatchPlan
from .training_distributed import DistributedRecovery
from .training_errors import TrainingRuntimeError
from .training_identity import identity
from .training_resume import TrainingRecovery

TORCH_STATE_FORMAT = "ovlab.torch-indexed-state/v1"


def torch_numerics() -> dict[str, Any]:
    """Record the active kernel settings inside the trainer's runtime scope."""
    import torch

    settings = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if torch.cuda.is_available():
        cuda = torch.backends.cuda
        settings.update(
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=cuda.matmul.allow_tf32,
            flash_sdp=cuda.flash_sdp_enabled(),
            math_sdp=cuda.math_sdp_enabled(),
            efficient_sdp=cuda.mem_efficient_sdp_enabled(),
            cudnn_sdp=getattr(cuda, "cudnn_sdp_enabled", lambda: False)(),
        )
    return settings


class TorchIndexedRecovery:
    """Track consumed batches and save at completed optimizer boundaries.

    Call after TrainingRecovery.restore() and after constructing the model
    and optimizer. A missing recovery manager enables the same data order
    without writing snapshots. Evidence must support weights_only loading.
    """

    def __init__(
        self, recovery: TrainingRecovery | DistributedRecovery | None, *, plan: TrainingBatchPlan,
        load_batch: Callable[[tuple[int, ...]], Any], parameters: Mapping[str, Any],
        buffers: Mapping[str, Any], optimizer: Any, accumulation: int, max_steps: int,
        state_format: str = TORCH_STATE_FORMAT,
        track_numpy: bool = True,
    ):
        if any(type(n) is not int or n < 1 for n in (accumulation, max_steps)):
            raise TrainingRuntimeError("accumulation and max_steps must be positive integers")
        self.recovery = recovery
        self.plan, self._load_batch = plan, load_batch
        self.parameters, self.buffers = dict(parameters), dict(buffers)
        self.optimizer = optimizer
        self.accumulation, self.max_steps = accumulation, max_steps
        self.state_format, self.track_numpy = state_format, track_numpy
        self.cursor = plan.start()
        self.step = self.batches_consumed = 0
        self.evidence: dict[str, Any] = {}
        self.batch_indices: list[tuple[int, ...]] = []
        self._indices = None
        self._layout = self._optimizer_layout()
        if isinstance(recovery, DistributedRecovery):
            recovery.initialize(identity("torch-indexed", {
                "format": state_format, "plan": plan.sha256, "accumulation": accumulation,
                "max_steps": max_steps, "optimizer_layout": self._layout,
                "track_numpy": track_numpy, "numerics": torch_numerics(),
            }, length=64), self._restore)
        elif recovery is not None and recovery.point is not None:
            self._restore(recovery.point.path, recovery.point.step)

    def _optimizer_layout(self):
        # Optimizer.load_state_dict pairs parameters by position, even for
        # different tensors with identical shapes. Bind each slot to its name.
        names = {id(tensor): name for name, tensor in self.parameters.items()}
        groups = [[names.get(id(p)) for p in group["params"]] for group in self.optimizer.param_groups]
        slots = [name for group in groups for name in group]
        if (not names or len(slots) != len(self.parameters) or set(slots) != self.parameters.keys()
                or any(not isinstance(name, str) or not name for name in self.parameters)):
            raise TrainingRuntimeError("optimizer must cover the selected parameters exactly once")
        cls = type(self.optimizer)
        return {"class": f"{cls.__module__}.{cls.__qualname__}", "groups": groups}

    def next_batch(self):
        if self.step >= self.max_steps or len(self.batch_indices) >= self.accumulation:
            raise TrainingRuntimeError("cannot consume another batch before a completed optimizer boundary")
        if self._indices is None:
            self._indices = self.plan.repeating_batches(self.cursor)
        indices = next(self._indices)
        try:
            batch = self._load_batch(indices)
        except Exception:
            self._indices = None
            raise
        self.cursor = self.plan.advance(self.cursor, 1)
        self.batches_consumed += 1
        self.batch_indices.append(indices)
        return batch

    def checkpoint(self, step: int, *, evidence: Mapping[str, Any]) -> None:
        if (type(step) is not int or step != self.step + 1 or step > self.max_steps
                or self.batches_consumed != step * self.accumulation):
            raise TrainingRuntimeError("recovery requires a completed optimizer boundary")
        self.step = step
        self.evidence = dict(evidence)
        self.batch_indices = []
        if self.recovery is not None:
            self.recovery.checkpoint(step, self._save)

    def _cuda_rng_devices(self):
        import torch

        if not isinstance(self.recovery, DistributedRecovery):
            return range(torch.cuda.device_count())
        # A rank must not initialize CUDA contexts on its peers' devices.
        devices = {tensor.device.index for tensors in (self.parameters, self.buffers)
                   for tensor in tensors.values() if tensor.is_cuda}
        if self.recovery.device.type == "cuda":
            devices.add(self.recovery.device.index)
        return sorted(devices)

    def _save(self, path: Path) -> None:
        import torch

        if self._optimizer_layout() != self._layout:
            raise TrainingRuntimeError("optimizer parameter layout changed during training")
        numpy_rng = None
        if self.track_numpy:
            import numpy as np
            kind, keys, position, has_gaussian, gaussian = np.random.get_state()
            numpy_rng = (kind, torch.from_numpy(keys.astype("int64")), position, has_gaussian, gaussian)
        torch.save({
            "format": self.state_format, "step": self.step, "cursor": self.cursor.document(),
            "parameters": {k: v.detach() for k, v in self.parameters.items()},
            "buffers": {k: v.detach() for k, v in self.buffers.items()},
            "optimizer": self.optimizer.state_dict(), "optimizer_layout": self._layout,
            "numerics": torch_numerics(),
            "python_rng": random.getstate(), "numpy_rng": numpy_rng, "torch_rng": torch.get_rng_state(),
            "cuda_rng": [torch.cuda.get_rng_state(index) for index in self._cuda_rng_devices()],
            "evidence": self.evidence,
        }, path)

    def _restore(self, path: Path | BinaryIO, step: int) -> None:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(state, dict) or state.get("format") != self.state_format
                or type(state.get("step")) is not int or state["step"] != step or not 1 <= step <= self.max_steps
                or not isinstance(state.get("evidence"), dict)):
            raise TrainingRuntimeError("invalid recovery state format, step or evidence")
        try:
            cursor = self.plan.restore(state.get("cursor"))
        except ValueError as exc:
            raise TrainingRuntimeError(f"invalid recovery cursor: {exc}") from exc
        consumed = step * self.accumulation
        if cursor != self.plan.advance(self.plan.start(), consumed):
            raise TrainingRuntimeError("recovery cursor does not match the saved optimizer step")
        if state.get("optimizer_layout") != self._layout:
            raise TrainingRuntimeError("recovery optimizer type or parameter layout changed")
        numerics = torch_numerics()
        saved_numerics = state.get("numerics")
        if not isinstance(saved_numerics, dict):
            raise TrainingRuntimeError("missing recovery PyTorch numerical settings")
        if saved_numerics != numerics:
            changed = sorted(k for k in set(saved_numerics) | set(numerics)
                             if k not in saved_numerics or k not in numerics or saved_numerics[k] != numerics[k])
            raise TrainingRuntimeError(f"recovery PyTorch numerical settings changed: {', '.join(changed)}")
        # Validate all inventories before copying even the first live tensor.
        inventories = (("parameters", self.parameters), ("buffers", self.buffers))
        for key, tensors in inventories:
            if not isinstance(state.get(key), dict) or state[key].keys() != tensors.keys():
                raise TrainingRuntimeError(f"recovery {key} inventory changed")
            for name, tensor in tensors.items():
                saved = state[key][name]
                if not torch.is_tensor(saved) or saved.shape != tensor.shape or saved.dtype != tensor.dtype:
                    raise TrainingRuntimeError(f"recovery tensor changed: {name}")
        devices = self._cuda_rng_devices()
        if not isinstance(state.get("cuda_rng"), list) or len(state["cuda_rng"]) != len(devices):
            raise TrainingRuntimeError("recovery CUDA inventory changed")
        if "numpy_rng" not in state or (state["numpy_rng"] is not None) != self.track_numpy:
            raise TrainingRuntimeError("recovery NumPy RNG policy changed")
        try:
            random.Random(0).setstate(state["python_rng"])
            torch.Generator().set_state(state["torch_rng"])
            for index, rng in zip(devices, state["cuda_rng"]):
                torch.Generator(device=f"cuda:{index}").set_state(rng)
            if self.track_numpy:
                import numpy as np
                kind, keys, position, has_gaussian, gaussian = state["numpy_rng"]
                numpy_rng = (kind, keys.numpy().astype("uint32"), position, has_gaussian, gaussian)
                np.random.RandomState(0).set_state(numpy_rng)
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise TrainingRuntimeError(f"invalid recovery RNG state: {exc}") from exc
        try:
            self.optimizer.load_state_dict(state["optimizer"])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise TrainingRuntimeError(f"invalid recovery optimizer state: {exc}") from exc
        with torch.no_grad():
            for key, tensors in inventories:
                for name, tensor in tensors.items():
                    tensor.copy_(state[key][name])
        self.step, self.cursor, self.batches_consumed = step, cursor, consumed
        self.evidence = state["evidence"]
        if self.track_numpy:
            np.random.set_state(numpy_rng)
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        for index, rng in zip(devices, state["cuda_rng"]):
            torch.cuda.set_rng_state(rng, index)

"""Measure an offline evaluation independently of its output and model type."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

from ovlab_core.offline_comparison import OfflinePredictions


def packed_storage(layouts, *, weights_path: Path, manifest_path: Path) -> dict:
    """Summarize a verified overlay. The denominator counts targeted linear weights."""
    payload = dense = weights = count = 0
    for layout in layouts:
        sizes = layout.byte_accounting()
        payload += sizes["payload_bytes"]
        dense += sizes["bf16_bytes"]
        weights += layout.out_features * layout.in_features
        count += 1
    file_bytes = weights_path.stat().st_size
    if not weights or not 0 < payload <= file_bytes:
        raise ValueError("packed storage requires nonempty layouts fitting the weight file")
    return {"layer_count": count, "weight_count": weights, "payload_bytes": payload,
            "weight_file_bytes": file_bytes, "serialized_bytes": file_bytes + manifest_path.stat().st_size,
            "bf16_bytes": dense, "bits_per_weight": 8 * payload / weights,
            "targeted_weight_storage_ratio": payload / dense}


def measure_offline(evaluate, *, device="cpu", storage=None) -> OfflinePredictions:
    """Time one complete, already-loaded evaluation and attach optional overlay sizes.

    CUDA uses the process allocator on one device. Use an isolated worker, as
    resetting peak stats affects other workloads on that device in the process.
    """
    cuda = None
    if str(device) != "cpu":
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("offline timing supports CPU or CUDA")
        cuda = torch.cuda
        if device.index is None:
            device = torch.device("cuda", cuda.current_device())
        cuda.synchronize(device)
        cuda.reset_peak_memory_stats(device)
    start = perf_counter_ns()
    result = evaluate()
    if cuda is not None:
        cuda.synchronize(device)
    elapsed = perf_counter_ns() - start
    if not isinstance(result, OfflinePredictions) or not result.predictions:
        raise ValueError("offline evaluation must return nonempty OfflinePredictions")
    resources = {"device": str(device), "elapsed_ns": elapsed, "sample_count": len(result.predictions),
                 "mean_latency_ms": elapsed / (1e6 * len(result.predictions)),
                 "peak_allocated_bytes": cuda.max_memory_allocated(device) if cuda is not None else None}
    if storage is not None:
        resources["storage"] = storage
    return replace(result, resources=resources)

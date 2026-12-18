"""Offline system-performance reports over finalized canonical training runs."""

from __future__ import annotations

import math

from pathlib import Path

from .statistics import _descriptive_statistics

from ovlab_runner.evidence import TrainingEvidence

from .key_parameters import training_parameters

TRAINING_REPORT_SCHEMA = "ovlab.training-performance-report/v1"

def _gradient_clipping(metrics):
    """Count recorded clipping decisions, including joint scaling of small groups."""
    norms, clipped = {}, {}
    recorded_steps = clipped_steps = 0
    for row in metrics:
        groups = row.get("gradient_group_norms")
        scaled = row.get("gradient_clipped_groups")
        if (not isinstance(groups, dict) or not groups or not isinstance(scaled, list)
                or any(not name or type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       for name, value in groups.items())
                or any(not isinstance(name, str) or name not in groups for name in scaled)
                or len(scaled) != len(set(scaled))):
            continue
        recorded_steps += 1
        clipped_steps += bool(scaled)
        for name, value in groups.items():
            norms.setdefault(name, []).append(value)
        for name in scaled:
            clipped[name] = clipped.get(name, 0) + 1
    if not recorded_steps:
        return None

    def summary(count, hits):
        return {"recorded_steps": count, "clipped_steps": hits, "clipped_fraction": hits / count}

    return {
        **summary(recorded_steps, clipped_steps),
        "groups": {
            name: {**summary(len(values), clipped.get(name, 0)), "gradient_norm": _descriptive_statistics(values)}
            for name, values in sorted(norms.items())
        },
    }


def build_training_performance_model(training_run: str | Path | TrainingEvidence, *, key_parameters=None) -> dict[str, object]:
    run = training_run if isinstance(training_run, TrainingEvidence) else TrainingEvidence(training_run)
    manifest, result, plan, evidence, metrics = run.manifest, run.result, run.plan, run.data_flow, run.metrics
    allocated = [float(row["gpu_memory_allocated_bytes"]) / (1024 * 1024) for row in metrics if isinstance(row.get("gpu_memory_allocated_bytes"), int | float)]
    reserved = [float(row["gpu_memory_reserved_bytes"]) / (1024 * 1024) for row in metrics if isinstance(row.get("gpu_memory_reserved_bytes"), int | float)]
    peak_allocated = [float(row["gpu_memory_peak_bytes"]) / (1024 * 1024) for row in metrics if isinstance(row.get("gpu_memory_peak_bytes"), int | float)]
    peak_reserved = [float(row["gpu_memory_peak_reserved_bytes"]) / (1024 * 1024) for row in metrics if isinstance(row.get("gpu_memory_peak_reserved_bytes"), int | float)]
    gflops = [float(row["estimated_gflops"]) for row in metrics if isinstance(row.get("estimated_gflops"), int | float)]
    loss = [float(row["training_loss"]) for row in metrics if isinstance(row.get("training_loss"), int | float)]
    duration = [float(row["step_duration_ms"]) for row in metrics if isinstance(row.get("step_duration_ms"), int | float)]
    compute_identity = None
    for row in metrics:
        row_performance = row.get("performance", {})
        compute = row_performance.get("estimated_compute", {}) if isinstance(row_performance, dict) else {}
        if isinstance(compute, dict) and compute.get("method"):
            compute_identity = {
                key: compute.get(key) for key in ("method", "formula", "qualification")
            }
            break
    performance = result.get("performance", {})
    parameter_counts = performance.get("parameter_counts", {}) if isinstance(performance, dict) else {}
    if not isinstance(parameter_counts, dict) or not parameter_counts:
        parameter_counts = {
            "total": result.get("total_parameter_count"),
            "trainable": result.get("trainable_parameter_count"),
            "frozen": result.get("frozen_parameter_count"),
            "adapter": result.get("adapter_parameter_count"),
            "trainable_adapter": result.get("trainable_adapter_parameter_count"),
        }
    return {
        "schema_version": TRAINING_REPORT_SCHEMA,
        "training_run_id": run.run_id,
        "status": result.get("status"),
        "scientific_training_id": manifest.get("scientific_training_id"),
        "execution_plan_id": manifest.get("execution_plan_id"),
        "checkpoint_id": manifest.get("checkpoint_id"),
        "profile_id": plan.get("scientific", {}).get("profile", {}).get("id") if isinstance(plan.get("scientific"), dict) else None,
        "parameter_counts": parameter_counts,
        "key_parameters": training_parameters(plan, result, manifest, evidence, key_parameters),
        "system_metrics": {
            "schema_version": "ovlab.system-metrics-summary/v1",
            "sample_count": len(metrics),
            "vram_source": "pytorch-cuda-caching-allocator",
            "vram_qualification": "policy/trainer process allocator counters; not whole-device NVML memory usage",
            "peak_allocated_bytes": result.get("peak_vram_bytes"),
            "peak_reserved_bytes": result.get("peak_reserved_vram_bytes"),
            "estimated_compute_method": performance.get("estimated_compute_method") if isinstance(performance, dict) else None,
            "compute_qualification": "analytical dense-parameter/token proxy; not measured hardware FLOPs",
            "compute_estimator": compute_identity,
            "estimated_total_gflops": sum(gflops) if gflops else None,
            "statistics": {
                "allocated_mib": _descriptive_statistics(allocated),
                "reserved_mib": _descriptive_statistics(reserved),
                "peak_allocated_mib": _descriptive_statistics(peak_allocated),
                "peak_reserved_mib": _descriptive_statistics(peak_reserved),
                "estimated_gflops_per_step": _descriptive_statistics(gflops),
                "training_loss": _descriptive_statistics(loss),
                "gradient_clipping": _gradient_clipping(metrics),
                "optimizer_step_duration_ms": _descriptive_statistics(duration),
            },
        },
        "series": {
            "allocated_mib": allocated, "reserved_mib": reserved,
            "peak_allocated_mib": peak_allocated, "peak_reserved_mib": peak_reserved,
            "estimated_gflops": gflops, "training_loss": loss,
            "optimizer_step_duration_ms": duration,
        },
        "source": run.provenance,
    }

def _chart_model(model: dict[str, object]) -> dict[str, object]:
    series = model["series"]
    return {"tasks": [{"task_id": "training", "episodes": [{
        "episode_id": "optimizer-steps",
        "trace_view": {
            "vram_allocated_mib": series["allocated_mib"],
            "vram_reserved_mib": series["reserved_mib"],
            "vram_peak_allocated_mib": series["peak_allocated_mib"],
            "vram_peak_reserved_mib": series["peak_reserved_mib"],
            "vram_statistics_mib": {
                "allocated": _descriptive_statistics(series["allocated_mib"]),
                "reserved": _descriptive_statistics(series["reserved_mib"]),
                "peak_allocated": _descriptive_statistics(series["peak_allocated_mib"]),
                "peak_reserved": _descriptive_statistics(series["peak_reserved_mib"]),
            },
            "estimated_gflops": series["estimated_gflops"],
            "estimated_gflops_statistics": _descriptive_statistics(series["estimated_gflops"]),
        },
    }]}]}

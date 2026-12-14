"""Offline system-performance reports over finalized canonical training runs."""

from __future__ import annotations

import hashlib

import html

import json

import math

from pathlib import Path

from .derived import _descriptive_statistics

from ovlab_runner.canonical_readers import read_json as _read_json, read_metrics as _read_metrics, verify_training_run as _verify_training_run

from .key_parameters import training_parameters

TRAINING_REPORT_SCHEMA = "ovlab.training-performance-report/v1"

TRAINING_REPORT_MANIFEST_SCHEMA = "ovlab.training-performance-report-manifest/v1"

TRAINING_REPORT_RENDERER = "ovlab-training-performance-html@1.2.0"

def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()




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


def build_training_performance_model(training_run: str | Path, *, key_parameters=None) -> dict[str, object]:
    root = Path(training_run).expanduser().resolve()
    manifest = _verify_training_run(root)
    result = _read_json(root / "result.json")
    plan = _read_json(root / "training-plan.json")
    evidence = _read_json(root / "data-flow.json") if (root / "data-flow.json").is_file() else None
    metrics = _read_metrics(root / "metrics.jsonl")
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
        "training_run_id": manifest.get("run_id", root.name),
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
        "source": {
            "training_manifest_sha256": _sha256(root / "manifest.json"),
            "metrics_sha256": _sha256(root / "metrics.jsonl"),
            "result_sha256": _sha256(root / "result.json"),
            "plan_sha256": _sha256(root / "training-plan.json"),
            "data_flow_sha256": _sha256(root / "data-flow.json") if (root / "data-flow.json").is_file() else None,
        },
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

def _html(model: dict[str, object], chart_statistics: dict[str, dict[str, object]]) -> str:
    counts = model["parameter_counts"]
    system = model["system_metrics"]
    parameter_groups = []
    for group in model["key_parameters"]:
        items = []
        for item in group["items"]:
            value = "Unavailable" if item["value"] is None else str(item["value"])
            source = item["source"] or "Not recorded"
            items.append(
                '<div class="parameter-item"><dt>' + html.escape(item["label"]) + '</dt>'
                '<dd class="parameter-value">' + html.escape(value) + '</dd>'
                '<dd class="parameter-source">' + html.escape(source) + '</dd></div>'
            )
        parameter_groups.append(
            '<div class="parameter-group"><h3>' + html.escape(group["title"]) + '</h3><dl>'
            + ''.join(items) + '</dl></div>'
        )
    rows = []
    for chart_id in ("vram_tracking", "estimated_compute"):
        rows.append(
            f'<h3>{html.escape(chart_id.replace("_", " ").title())}</h3>'
            f'<object class="chart" type="image/svg+xml" data="assets/{chart_id}.svg"></object>'
            '<table><thead><tr><th>Series</th><th>Unit</th><th>n</th><th>Min</th><th>Median</th><th>Mean</th><th>P95</th><th>Max</th></tr></thead><tbody>'
            + "".join(
                "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                    row.get("series"), row.get("unit"), row.get("n"), row.get("minimum"),
                    row.get("median"), row.get("mean"), row.get("p95"), row.get("maximum"),
                )) + "</tr>"
                for row in chart_statistics[chart_id]["rows"]
            ) + "</tbody></table>"
        )
    estimator = system.get("compute_estimator")
    estimator_html = "" if not isinstance(estimator, dict) else (
        f'<p><strong>{html.escape(str(estimator.get("method")))}</strong>: '
        f'<code>{html.escape(str(estimator.get("formula")))}</code>. '
        f'{html.escape(str(estimator.get("qualification")))}</p>'
    )
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OVLAB training performance {html.escape(str(model["training_run_id"]))}</title><style>
body{{font-family:system-ui,sans-serif;background:#f2f4f7;color:#172033;margin:0}}main{{max-width:1180px;margin:auto;padding:28px}}section{{background:#fff;border:1px solid #d0d5dd;border-radius:10px;padding:18px;margin:16px 0}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #e4e7ec;padding:8px;text-align:left}}code{{overflow-wrap:anywhere}}.chart{{width:100%;height:430px}}.parameter-groups{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(180px,100%),1fr));gap:12px;align-items:start}}.parameter-group{{border:1px solid #cfdaeb;border-top:3px solid #2563a6;border-radius:6px;background:#f7faff;padding:14px;min-width:0}}.parameter-group h3{{margin:0 0 10px}}.parameter-group dl{{margin:0}}.parameter-item{{border-top:1px solid #dbe5f0;padding:8px 0;overflow-wrap:anywhere}}.parameter-item dt{{font-size:13px;color:#465b71}}.parameter-item dd{{margin:2px 0 0}}.parameter-value{{font-weight:700;color:#174e8a;font-variant-numeric:tabular-nums}}.parameter-source{{color:#52677c;font:11px/1.4 ui-monospace,monospace}}section>table{{display:block;max-width:100%;overflow-x:auto}}
</style></head><body><main><h1>OVLAB training performance report</h1><section><h2>Identity</h2><p><strong>Training run:</strong> <code>{html.escape(str(model["training_run_id"]))}</code><br><strong>Status:</strong> {html.escape(str(model["status"]))}<br><strong>Checkpoint:</strong> <code>{html.escape(str(model["checkpoint_id"]))}</code></p></section>
<section><h2>Key parameters</h2><p>Recorded configuration and model details. Source paths beginning with run/ refer to canonical run evidence; unavailable values were not recorded.</p><div class="parameter-groups">{''.join(parameter_groups)}</div></section>
<section><h2>Model complexity</h2><table><thead><tr><th>Total</th><th>Trainable</th><th>Frozen</th><th>Adapter</th><th>Trainable adapter</th></tr></thead><tbody><tr><td>{counts.get("total", "unavailable")}</td><td>{counts.get("trainable", "unavailable")}</td><td>{counts.get("frozen", "unavailable")}</td><td>{counts.get("adapter", "unavailable")}</td><td>{counts.get("trainable_adapter", "unavailable")}</td></tr></tbody></table></section>
<section><h2>System telemetry</h2><p>VRAM source: {html.escape(str(system["vram_source"]))}; {html.escape(str(system["vram_qualification"]))}. Compute: {html.escape(str(system["compute_qualification"]))}.</p>{estimator_html}<p><strong>Peak allocated:</strong> {system.get("peak_allocated_bytes", "unavailable")} bytes · <strong>Peak reserved:</strong> {system.get("peak_reserved_bytes", "unavailable")} bytes · <strong>Estimated total:</strong> {system.get("estimated_total_gflops", "unavailable")} GFLOPs</p>{''.join(rows)}</section>
<section><h2>Provenance</h2><p>Canonical training evidence is read-only. Full data, estimator formulas and source checksums are in <a href="report.json">report.json</a>.</p></section></main></body></html>'''

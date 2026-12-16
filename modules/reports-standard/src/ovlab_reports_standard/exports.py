"""Readable isolated and grouped exports from immutable canonical runs."""

from __future__ import annotations

import csv

from datetime import datetime, timezone

import hashlib
import importlib.util

import io

import json

import math

from pathlib import Path

import re

import uuid

import numpy as np

from .action_metadata import component_names as _action_component_names, trace_action_spec, shared_action_spec

from ovlab_runner.artifacts.codec import TraceCodec

from ovlab_runner.artifacts.layout import safe_key

from .derived import _canonical_bytes, _chart_svg, _descriptive_statistics, _json, _sha256, build_report_model

from ovlab_runner.errors import ArtifactError

from ovlab_runner.canonical_readers import verify_evaluation_run as verify_run

from .isolated_index import render_isolated_index

from .comparison_index import build_evaluation_comparison

EXPORT_METADATA_SCHEMA = "ovlab.export-metadata/v2"

EXPORT_ENGINE_VERSION = "2.2.0"

ISOLATED_TEMPLATE = "isolated-default-v1"

GROUPED_TEMPLATE = "grouped-default-v1"

LEGACY_EXPORT_SPEC_SCHEMA = "ovlab.export-spec/v1"

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

_FIGURE_FORMATS = ("png", "pdf")

_SVG_NOTE = ("The compact SVG renderer omits PNG, PDF and extended plots. "
             "The full numerical tables are available as CSV.")

_ACTION_METRICS = (
    ("action.variance", "Action variance"),
    ("action.smoothness_1", "First-order smoothness"),
    ("action.smoothness_2", "Second-order smoothness"),
)

_ACTION_METRIC_IDS = frozenset(metric_id for metric_id, _ in _ACTION_METRICS)

def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(_canonical_bytes(value))
    temporary.replace(path)

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def _portable_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ArtifactError(f"{label} must be a portable identifier")
    return value

def _csv_bytes(rows: list[dict[str, object]]) -> bytes:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        values = {}
        for key in columns:
            value = row.get(key)
            if value is None:
                values[key] = ""
            elif isinstance(value, float):
                values[key] = format(value, ".12g")
            elif isinstance(value, (dict, list, tuple)):
                values[key] = json.dumps(value, sort_keys=True, separators=(",", ":"))
            else:
                values[key] = str(value)
        writer.writerow(values)
    return stream.getvalue().encode("utf-8")

def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_csv_bytes(rows))

def figure_backend(requested):
    """Resolve once per publication. Installed renderer failures remain visible."""
    if requested == "auto":
        return "matplotlib" if importlib.util.find_spec("matplotlib") is not None else "svg"
    if requested not in ("matplotlib", "svg"):
        raise ArtifactError("unknown export figure backend")
    return requested


def _svg_chart(root, name, title, builder, episodes):
    root.mkdir(parents=True, exist_ok=True)
    model = {"tasks": [{"episodes": episodes}]}
    (root / f"{name}.svg").write_text(_chart_svg(title, builder, model), encoding="utf-8")


def _episode_svg(episode, root):
    prefix = episode["episode_key"]
    view = {"action_series": episode["actions"], "action_spec": episode["action_spec"],
            "inference_latency_ms": episode["inference_ms"]}
    selected = [{"trace_view": view}]
    _svg_chart(root, f"{prefix}__inference-latency", "Policy inference", "latency_distribution", selected)
    # The standard SVG chart has seven series colours. Never truncate a larger vector.
    if any(len(row) > 7 for row in episode["actions"]):
        return [f"{episode['episode_id']} has more than seven action components. See the time series CSV."]
    _svg_chart(root, f"{prefix}__actions-over-time", "Applied actions", "action_timeseries", selected)
    return []


def _plot_backend():
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise ArtifactError("the export figure backend requires matplotlib") from exc
    return plt

def _save_figure(figure, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in _FIGURE_FORMATS:
        path = base.with_suffix(f".{suffix}")
        metadata = (
            {"Creator": "OVLAB", "Producer": "OVLAB", "CreationDate": None, "ModDate": None}
            if suffix == "pdf"
            else {"Software": "OVLAB"}
        )
        figure.savefig(path, format=suffix, dpi=160, bbox_inches="tight", metadata=metadata)
        outputs.append(path)
    _plot_backend().close(figure)
    return outputs

def _statistics_rows(category: str, series: dict[str, list[float]], **identity) -> list[dict[str, object]]:
    rows = []
    for name, values in series.items():
        rows.append({
            **identity,
            "category": category,
            "series": name,
            **_descriptive_statistics(values),
        })
    return rows

def _source_configuration(run_path: Path) -> dict[str, object]:
    rows = []
    for name in ("source_config.yaml", "resolved_config.yaml"):
        path = run_path / name
        if path.is_file():
            rows.append({"path": name, "sha256": _sha256(path)})
    return {"canonical_files": rows}

def _first_episode_metadata(run_path: Path) -> dict[str, object]:
    for path in sorted((run_path / "tasks").glob("*/episodes/*/metadata.json")):
        return _json(path)
    return {}

def _model_key(record: dict[str, object]) -> str:
    identity = {
        "model": record["identity"].get("model"),
        "checkpoint": record["identity"].get("checkpoint"),
    }
    return hashlib.sha256(_canonical_bytes(identity)).hexdigest()

def _model_columns(record: dict[str, object]) -> dict[str, object]:
    model = record["identity"].get("model") or {}
    checkpoint = record["identity"].get("checkpoint") or {}
    method = model.get("method") or {}
    configuration = model.get("configuration") or {}
    runtime = configuration.get("runtime") or {}
    quantization = method.get("quantization") or runtime.get("quantization")
    model_name = model.get("name") or method.get("method_id") or "unknown-model"
    method_id = method.get("method_id")
    label_parts = [str(model_name)]
    if method_id and method_id != model_name:
        label_parts.append(str(method_id))
    if quantization and quantization != "none":
        label_parts.append(str(quantization))
    return {
        "model_key": _model_key(record),
        "model": model_name,
        "model_label": " / ".join(label_parts),
        "method_family": method.get("family"),
        "method_id": method_id,
        "quantization": quantization,
        "checkpoint": checkpoint.get("checkpoint_id") or checkpoint.get("repository"),
    }

def _source_record(run_path: Path) -> dict[str, object]:
    verification = verify_run(run_path)
    model = build_report_model(run_path)
    metadata = _first_episode_metadata(run_path)
    started = _json(run_path / "manifest.started.json")
    episode_model = metadata.get("model", {}) if isinstance(metadata, dict) else {}
    episode_checkpoint = metadata.get("checkpoint", {}) if isinstance(metadata, dict) else {}
    policy = model.get("policy") or {}
    identity = {
        "experiment": metadata.get("experiment") or {
            "id": model["run"].get("experiment"),
            "name": model["run"].get("experiment_name"),
        },
        "model": episode_model or {
            "name": policy.get("name"),
            "version": policy.get("version"),
            "method": policy.get("method_descriptor"),
        },
        "checkpoint": episode_checkpoint or policy.get("model_identity") or {},
    }
    integrity = run_path / "integrity.json"
    return {
        "run_id": str(model["run"]["run_id"]),
        "path": run_path,
        "integrity_sha256": _sha256(integrity),
        "scientific_config_hash": model["run"].get("scientific_config_hash"),
        "status": model["run"].get("status"),
        "suite": _suite(model),
        "model": model,
        "identity": identity,
        "configuration": _source_configuration(run_path),
        "created_at_utc": started.get("created_at_utc"),
        "verification": verification,
    }

def _suite(model: dict[str, object]) -> str | None:
    suites = tuple(dict.fromkeys(task.get("suite_id") for task in model["tasks"] if task.get("suite_id")))
    if suites:
        return suites[0] if len(suites) == 1 else ",".join(suites)
    from ovlab_runner.historical_metadata import legacy_suite
    return legacy_suite(model["tasks"])

def _episode_data(record: dict[str, object], selected_episode_id: str | None = None) -> list[dict[str, object]]:
    codec = TraceCodec()
    rows = []
    model_columns = _model_columns(record)
    for task in record["model"]["tasks"]:
        for episode in task["episodes"]:
            episode_id = str(episode["episode_id"])
            if selected_episode_id is not None and episode_id != selected_episode_id:
                continue
            episode_path = record["path"] / episode["canonical_episode_path"]
            trace = codec.decode(episode_path)
            actions = [list(map(float, item.applied_action)) for item in trace.executed_actions]
            requested = [list(map(float, item.requested_action)) for item in trace.executed_actions]
            inference = [item.inference_duration_ns / 1_000_000 for item in trace.policy_predictions]
            rpc = [item.metadata.get("rpc_round_trip_duration_ns") for item in trace.policy_predictions]
            rpc = [float(value) / 1_000_000 for value in rpc if isinstance(value, int)]
            closed = [item.metadata.get("closed_loop_step_duration_ns") for item in trace.executed_actions]
            closed = [float(value) / 1_000_000 for value in closed if isinstance(value, int)]
            positions = []
            for observation in trace.observations:
                for proprioception in observation.proprioception:
                    values = np.asarray(proprioception.values).reshape(-1)
                    if proprioception.name in {"robot.eef.position", "robot.proprioception"} and values.size >= 3 and tuple(proprioception.units[:3]) == ("m", "m", "m"):
                        positions.append([float(value) for value in values[:3]])
                        break
            rows.append({
                "run_id": record["run_id"],
                **model_columns,
                "task_id": str(task["task_id"]),
                "episode_id": episode_id,
                "episode_key": safe_key(episode_id),
                "rollout_index": episode["rollout_index"],
                "seed": episode["seed"],
                "terminal_status": episode["terminal_status"],
                "success": bool(episode["success"]),
                "instruction": episode["instruction"],
                "action_spec": trace_action_spec(trace),
                "actions": actions,
                "requested_actions": requested,
                "inference_ms": inference,
                "rpc_ms": rpc,
                "closed_loop_ms": closed,
                "eef_positions": positions,
                "metrics": episode["metrics"],
            })
    if selected_episode_id is not None and not rows:
        raise ArtifactError(f"episode is not present in canonical run: {selected_episode_id}")
    return rows

def _action_metric_rows(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for episode in episodes:
        metrics = {
            str(metric.get("metric_id")): metric
            for metric in episode["metrics"]
            if str(metric.get("metric_id")) in _ACTION_METRIC_IDS
        }
        for metric_id, label in _ACTION_METRICS:
            metric = metrics.get(metric_id)
            from .contracts import result_compatibility
            incompatible = metric is not None and result_compatibility(metric)["status"] == "incompatible"
            unavailable_reason = "Recorded method version, unit or scope is unsupported by this presentation" if incompatible else "metric was not enabled or recorded"
            if metric is None or incompatible:
                rows.append({
                    "run_id": episode["run_id"],
                    "model_key": episode["model_key"],
                    "model": episode["model"],
                    "model_label": episode["model_label"],
                    "method_family": episode["method_family"],
                    "method_id": episode["method_id"],
                    "quantization": episode["quantization"],
                    "checkpoint": episode["checkpoint"],
                    "task_id": episode["task_id"],
                    "episode_id": episode["episode_id"],
                    "rollout_index": episode["rollout_index"],
                    "seed": episode["seed"],
                    "success": episode["success"],
                    "terminal_status": episode["terminal_status"],
                    "metric_id": metric_id,
                    "metric_label": label,
                    "metric_version": None,
                    "metric_config_hash": None,
                    "status": "unavailable",
                    "value": None,
                    "unit": None,
                    "sample_count": 0,
                    "reason": unavailable_reason,
                })
                continue
            rows.append({
                "run_id": episode["run_id"],
                "model_key": episode["model_key"],
                "model": episode["model"],
                "model_label": episode["model_label"],
                "method_family": episode["method_family"],
                "method_id": episode["method_id"],
                "quantization": episode["quantization"],
                "checkpoint": episode["checkpoint"],
                "task_id": episode["task_id"],
                "episode_id": episode["episode_id"],
                "rollout_index": episode["rollout_index"],
                "seed": episode["seed"],
                "success": episode["success"],
                "terminal_status": episode["terminal_status"],
                "metric_id": metric_id,
                "metric_label": label,
                "metric_version": metric.get("metric_version"),
                "metric_config_hash": metric.get("metric_config_hash"),
                "status": metric.get("status"),
                "value": metric.get("value") if metric.get("status") == "available" else None,
                "unit": metric.get("unit"),
                "sample_count": metric.get("sample_count"),
                "reason": metric.get("reason"),
            })
    return rows

def _action_metric_summary(
    rows: list[dict[str, object]], *, scope: str, group_fields: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row.get(field) for field in group_fields) + (row["metric_id"],)
        grouped.setdefault(key, []).append(row)
    summary = []
    for key, selected in grouped.items():
        metric_id = str(key[-1])
        values = [
            float(row["value"])
            for row in selected
            if row.get("status") == "available"
            and isinstance(row.get("value"), (int, float))
            and math.isfinite(float(row["value"]))
        ]
        statuses = [str(row.get("status")) for row in selected]
        reasons = sorted({str(row["reason"]) for row in selected if row.get("reason")})
        units = sorted({str(row["unit"]) for row in selected if row.get("unit")})
        versions = sorted({str(row["metric_version"]) for row in selected if row.get("metric_version")})
        configurations = sorted({
            str(row["metric_config_hash"]) for row in selected if row.get("metric_config_hash")
        })
        identity = {field: value for field, value in zip(group_fields, key[:-1])}
        summary.append({
            "scope": scope,
            **identity,
            "metric_id": metric_id,
            "metric_label": next(label for candidate, label in _ACTION_METRICS if candidate == metric_id),
            "metric_version": versions[0] if len(versions) == 1 else None,
            "metric_config_hash": configurations[0] if len(configurations) == 1 else None,
            "unit": units[0] if len(units) == 1 else None,
            "episode_count": len(selected),
            "available_count": len(values),
            "non_available_count": sum(status != "available" for status in statuses),
            "unavailable_count": statuses.count("unavailable"),
            "insufficient_data_count": statuses.count("insufficient_data"),
            "error_count": statuses.count("error"),
            "non_available_reasons": "; ".join(reasons) or None,
            **_descriptive_statistics(values),
        })
    return sorted(summary, key=lambda row: tuple(str(row.get(field) or "") for field in group_fields) + (str(row["metric_id"]),))

def _episode_statistics(episode: dict[str, object]) -> list[dict[str, object]]:
    actions = episode["actions"]
    components = _action_component_names(max((len(row) for row in actions), default=0), episode.get("action_spec"))
    series = {
        name: [row[index] for row in actions if len(row) > index]
        for index, name in enumerate(components)
    }
    rows = _statistics_rows(
        "applied_action", series,
        scope="episode", run_id=episode["run_id"], task_id=episode["task_id"],
        episode_id=episode["episode_id"],
    )
    rows.extend(_statistics_rows(
        "timing_ms",
        {
            "model_inference": episode["inference_ms"],
            "rpc_round_trip": episode["rpc_ms"],
            "closed_loop_step": episode["closed_loop_ms"],
        },
        scope="episode", run_id=episode["run_id"], task_id=episode["task_id"],
        episode_id=episode["episode_id"],
    ))
    return rows

def _aggregate_statistics(
    episodes: list[dict[str, object]], *, scope: str, run_id: str | None = None,
    group_name: str | None = None,
) -> list[dict[str, object]]:
    dimensions = max((len(row) for episode in episodes for row in episode["actions"]), default=0)
    names = _action_component_names(dimensions, shared_action_spec(episodes))
    identity = {"scope": scope, "group": group_name, "run_id": run_id, "task_id": None, "episode_id": None}
    rows = _statistics_rows(
        "applied_action",
        {
            name: [
                row[index] for episode in episodes for row in episode["actions"]
                if len(row) > index
            ]
            for index, name in enumerate(names)
        },
        **identity,
    )
    rows.extend(_statistics_rows(
        "timing_ms",
        {
            "model_inference": [value for episode in episodes for value in episode["inference_ms"]],
            "rpc_round_trip": [value for episode in episodes for value in episode["rpc_ms"]],
            "closed_loop_step": [value for episode in episodes for value in episode["closed_loop_ms"]],
        },
        **identity,
    ))
    rows.extend(_statistics_rows(
        "episode",
        {
            "success_indicator": [float(episode["success"]) for episode in episodes],
            "executed_steps": [float(len(episode["actions"])) for episode in episodes],
        },
        **identity,
    ))
    return rows

def _episode_timeseries(episode: dict[str, object]) -> list[dict[str, object]]:
    count = max(
        len(episode["actions"]), len(episode["requested_actions"]), len(episode["inference_ms"]),
        len(episode["rpc_ms"]), len(episode["closed_loop_ms"]), len(episode["eef_positions"]),
    )
    rows = []
    component_names = _action_component_names(max((len(row) for row in episode["actions"]), default=0), episode.get("action_spec"))
    for index in range(count):
        row = {"step": index}
        if index < len(episode["actions"]):
            row.update({f"applied_{name}": value for name, value in zip(component_names, episode["actions"][index])})
        if index < len(episode["requested_actions"]):
            row.update({f"requested_{name}": value for name, value in zip(component_names, episode["requested_actions"][index])})
        for key, values in (
            ("model_inference_ms", episode["inference_ms"]),
            ("rpc_round_trip_ms", episode["rpc_ms"]),
            ("closed_loop_step_ms", episode["closed_loop_ms"]),
        ):
            if index < len(values):
                row[key] = values[index]
        if index < len(episode["eef_positions"]):
            row.update(dict(zip(("eef_x_m", "eef_y_m", "eef_z_m"), episode["eef_positions"][index])))
        rows.append(row)
    return rows

def _episode_figures(episode: dict[str, object], root: Path) -> list[str]:
    plt = _plot_backend()
    omitted = []
    key = episode["episode_key"]
    actions = np.asarray(episode["actions"], dtype=np.float64)
    names = _action_component_names(actions.shape[1] if actions.ndim == 2 else 0, episode.get("action_spec"))

    figure, axis = plt.subplots(figsize=(10, 5))
    if actions.size:
        for index, name in enumerate(names):
            axis.plot(actions[:, index], label=name, linewidth=1.1)
        axis.legend(ncol=min(4, len(names)), fontsize=8)
    axis.set(title="Applied actions over time", xlabel="Control step", ylabel="Normalized command")
    axis.grid(alpha=.25)
    _save_figure(figure, root / f"{key}__actions-over-time")

    figure, axis = plt.subplots(figsize=(9, 5))
    if actions.size:
        axis.boxplot([actions[:, index] for index in range(actions.shape[1])], tick_labels=names, showfliers=True)
    axis.set(title="Applied action distributions", xlabel="Action component", ylabel="Normalized command")
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / f"{key}__action-boxplots")

    timing = {
        "Model inference": episode["inference_ms"],
        "RPC round trip": episode["rpc_ms"],
        "Closed loop": episode["closed_loop_ms"],
    }
    figure, axis = plt.subplots(figsize=(10, 5))
    for label, values in timing.items():
        if values:
            axis.plot(values, label=label, linewidth=1.2)
    if any(timing.values()):
        axis.legend()
    axis.set(title="Execution timing over time", xlabel="Ordered sample", ylabel="Duration (ms)")
    axis.grid(alpha=.25)
    _save_figure(figure, root / f"{key}__timing-over-time")

    positions = np.asarray(episode["eef_positions"], dtype=np.float64)
    if positions.ndim == 2 and positions.shape[0] >= 2 and positions.shape[1] == 3:
        figure = plt.figure(figsize=(8, 7))
        axis = figure.add_subplot(111, projection="3d")
        axis.plot(positions[:, 0], positions[:, 1], positions[:, 2], linewidth=1.5)
        axis.scatter(*positions[0], marker="o", label="start")
        axis.scatter(*positions[-1], marker="x", label="end")
        axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="End-effector trajectory")
        axis.legend()
        _save_figure(figure, root / f"{key}__eef-trajectory-3d")
    else:
        omitted.append("eef-trajectory-3d: canonical end-effector positions unavailable")
    return omitted

def _episode_action_metric_figure(episode: dict[str, object], root: Path) -> None:
    plt = _plot_backend()
    rows = _action_metric_rows([episode])
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for axis, row in zip(axes, rows):
        value = row.get("value")
        if row.get("status") == "available" and isinstance(value, (int, float)):
            axis.bar([0], [float(value)], color="#155eef", width=.55)
            axis.text(0, float(value), format(float(value), ".5g"), ha="center", va="bottom")
        else:
            axis.text(
                .5, .5, f"UNAVAILABLE\n{row.get('reason') or 'no reason recorded'}",
                ha="center", va="center", transform=axis.transAxes, wrap=True,
            )
        axis.set(
            title=str(row["metric_label"]),
            ylabel=str(row.get("unit") or "Canonical metric value"),
        )
        axis.set_xticks([])
        axis.grid(axis="y", alpha=.25)
    figure.suptitle("Canonical action metrics for this episode")
    figure.tight_layout()
    _save_figure(figure, root / f"{episode['episode_key']}__action-metrics")

def _action_metric_episode_figure(rows: list[dict[str, object]], root: Path) -> None:
    plt = _plot_backend()
    episode_order = []
    for row in rows:
        if row["episode_id"] not in episode_order:
            episode_order.append(row["episode_id"])
    positions = {episode_id: index for index, episode_id in enumerate(episode_order)}
    figure, axes = plt.subplots(3, 1, figsize=(max(9, len(episode_order) * .42), 11), sharex=True)
    for axis, (metric_id, label) in zip(axes, _ACTION_METRICS):
        selected = [
            row for row in rows
            if row["metric_id"] == metric_id and row.get("status") == "available"
            and isinstance(row.get("value"), (int, float))
        ]
        for success, marker, color, outcome in (
            (True, "o", "#039855", "success"),
            (False, "x", "#d92d20", "non-success"),
        ):
            outcome_rows = [row for row in selected if bool(row["success"]) is success]
            if outcome_rows:
                axis.scatter(
                    [positions[row["episode_id"]] for row in outcome_rows],
                    [float(row["value"]) for row in outcome_rows],
                    marker=marker, color=color, label=outcome, zorder=3,
                )
        if selected:
            ordered = sorted(selected, key=lambda row: positions[row["episode_id"]])
            axis.plot(
                [positions[row["episode_id"]] for row in ordered],
                [float(row["value"]) for row in ordered],
                color="#98a2b3", linewidth=.8, alpha=.65, zorder=1,
            )
            axis.legend(fontsize=8)
        unit = next((row.get("unit") for row in rows if row["metric_id"] == metric_id and row.get("unit")), None)
        axis.set(title=label, ylabel=str(unit or "Canonical value"))
        axis.grid(alpha=.25)
    axes[-1].set(xlabel="Episode (canonical order)")
    axes[-1].set_xticks(
        range(len(episode_order)), [episode_id[-8:] for episode_id in episode_order], rotation=45, ha="right",
    )
    figure.suptitle("Episode-level canonical action metrics")
    figure.tight_layout()
    _save_figure(figure, root / "action-metrics-by-episode")

def _action_metric_boxplots(
    rows: list[dict[str, object]], root: Path, *, group_field: str, display_field: str,
    title: str, filename: str,
) -> None:
    plt = _plot_backend()
    groups: list[object] = []
    labels: dict[object, str] = {}
    for row in rows:
        group = row.get(group_field)
        if group not in groups:
            groups.append(group)
            display = str(row.get(display_field) or group or "unknown")
            labels[group] = display[-20:] if display_field in {"run_id", "task_id"} else display
    figure, axes = plt.subplots(3, 1, figsize=(max(9, len(groups) * 1.1), 12))
    for axis, (metric_id, label) in zip(axes, _ACTION_METRICS):
        samples = []
        sample_labels = []
        for group in groups:
            values = [
                float(row["value"]) for row in rows
                if row.get(group_field) == group and row["metric_id"] == metric_id
                and row.get("status") == "available" and isinstance(row.get("value"), (int, float))
            ]
            if values:
                samples.append(values)
                sample_labels.append(labels[group])
        if samples:
            axis.boxplot(samples, tick_labels=sample_labels, showfliers=True)
        unit = next((row.get("unit") for row in rows if row["metric_id"] == metric_id and row.get("unit")), None)
        axis.set(title=label, ylabel=str(unit or "Canonical value"))
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=.25)
    axes[-1].set(xlabel=display_field.replace("_", " ").title())
    figure.suptitle(title)
    figure.tight_layout()
    _save_figure(figure, root / filename)

def _outcome_value(model: dict[str, object]) -> float | None:
    outcome = model["outcome"]
    if outcome["presentation"] == "success_rate":
        return outcome["success_rate"]
    if outcome["presentation"] == "binary_success":
        return float(bool(outcome["success"]))
    return None

def _metric_rows(records: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for record in records:
        for task in record["model"]["tasks"]:
            for metric in task["metrics"]:
                rows.append({
                    "run_id": record["run_id"],
                    "task_id": task["task_id"],
                    "metric_id": metric["metric_id"],
                    "metric_version": metric["metric_version"],
                    "metric_config_hash": metric["metric_config_hash"],
                    "status": metric["status"],
                    "value": metric["value"],
                    "unit": metric["unit"],
                    "n": metric["sample_count"],
                })
    return rows

def _validate_metric_compatibility(records: list[dict[str, object]]) -> None:
    incompatible = _incompatible_metrics(records)
    if incompatible:
        raise ArtifactError(
            f"grouped export contains incompatible metric schemas/units: {incompatible}"
        )

def _incompatible_metrics(records: list[dict[str, object]], task_ids: set[str] | None = None) -> list[str]:
    identities: dict[str, set[tuple[object, object, object]]] = {}
    for row in _metric_rows(records):
        if task_ids is not None and row["task_id"] not in task_ids:
            continue
        identities.setdefault(str(row["metric_id"]), set()).add((
            row["metric_version"], row["metric_config_hash"], row["unit"],
        ))
    incompatible = {metric_id for metric_id, values in identities.items() if len(values) > 1}
    for record in records:
        incompatible.update(str(row["metric_id"]) for row in record.get("metric_compatibility", [])
                            if row.get("status") == "incompatible")
    return sorted(incompatible)

def _episode_summary(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{
        "run_id": item["run_id"], "task_id": item["task_id"], "episode_id": item["episode_id"],
        "rollout_index": item["rollout_index"], "seed": item["seed"],
        "instruction": item["instruction"], "terminal_status": item["terminal_status"],
        "success": item["success"], "executed_steps": len(item["actions"]),
        "prediction_count": len(item["inference_ms"]),
    } for item in episodes]

def _run_overview_figures(record: dict[str, object], episodes: list[dict[str, object]], root: Path) -> list[str]:
    plt = _plot_backend()
    omitted = []
    task_groups: dict[str, list[dict[str, object]]] = {}
    for episode in episodes:
        task_groups.setdefault(episode["task_id"], []).append(episode)

    labels = list(task_groups)
    values = [sum(item["success"] for item in task_groups[label]) / len(task_groups[label]) for label in labels]
    figure, axis = plt.subplots(figsize=(max(8, len(labels) * .8), 5))
    axis.bar(range(len(labels)), values, color="#155eef")
    axis.set(title="Success rate by task", xlabel="Task", ylabel="Success rate", ylim=(0, 1))
    axis.set_xticks(range(len(labels)), [label[-18:] for label in labels], rotation=35, ha="right")
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / "success-by-task")

    dimensions = max((len(row) for episode in episodes for row in episode["actions"]), default=0)
    names = _action_component_names(dimensions, shared_action_spec(episodes))
    component_values = [
        [row[index] for episode in episodes for row in episode["actions"] if len(row) > index]
        for index in range(dimensions)
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    if component_values:
        axis.boxplot(component_values, tick_labels=names, showfliers=True)
    axis.set(title="Action distributions across the run", xlabel="Action component", ylabel="Normalized command")
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / "action-boxplots")

    figure, axis = plt.subplots(figsize=(max(8, len(episodes) * .7), 5))
    latency = [item["inference_ms"] for item in episodes if item["inference_ms"]]
    latency_labels = [item["episode_id"][-10:] for item in episodes if item["inference_ms"]]
    if latency:
        axis.boxplot(latency, tick_labels=latency_labels, showfliers=True)
    axis.set(title="Inference latency by episode", xlabel="Episode", ylabel="Duration (ms)")
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / "inference-latency-boxplots")

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(range(len(episodes)), [len(item["actions"]) for item in episodes], color="#7a5af8")
    axis.set(title="Episode lengths", xlabel="Episode", ylabel="Executed control steps")
    axis.set_xticks(range(len(episodes)), [item["episode_id"][-10:] for item in episodes], rotation=35, ha="right")
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / "episode-lengths")

    trajectories = [item for item in episodes if len(item["eef_positions"]) >= 2]
    if trajectories:
        figure = plt.figure(figsize=(8, 7))
        axis = figure.add_subplot(111, projection="3d")
        for item in trajectories:
            positions = np.asarray(item["eef_positions"])
            axis.plot(positions[:, 0], positions[:, 1], positions[:, 2], label=item["episode_id"][-8:])
        axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="End-effector trajectories")
        axis.legend(fontsize=7)
        _save_figure(figure, root / "eef-trajectories-3d")
    else:
        omitted.append("eef-trajectories-3d: canonical end-effector positions unavailable")
    action_metric_rows = _action_metric_rows(episodes)
    _action_metric_episode_figure(action_metric_rows, root)
    _action_metric_boxplots(
        action_metric_rows, root, group_field="task_id", display_field="task_id",
        title="Canonical action metrics by task", filename="action-metrics-by-task",
    )
    return omitted

def _wilson(successes: int, count: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if count == 0:
        return None, None
    proportion = successes / count
    denominator = 1 + z * z / count
    centre = (proportion + z * z / (2 * count)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)

def _run_summary(records: list[dict[str, object]], episode_map: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows = []
    for record in records:
        episodes = episode_map[record["run_id"]]
        successes = sum(item["success"] for item in episodes)
        lower, upper = _wilson(successes, len(episodes))
        latency = [value for item in episodes for value in item["inference_ms"]]
        rows.append({
            "run_id": record["run_id"],
            "experiment": record["identity"]["experiment"].get("name") or record["identity"]["experiment"].get("id"),
            "model": record["identity"]["model"].get("name"),
            "checkpoint": record["identity"]["checkpoint"].get("checkpoint_id") or record["identity"]["checkpoint"].get("repository"),
            "suite": record["suite"],
            "episodes": len(episodes), "successes": successes,
            "success_rate": successes / len(episodes) if episodes else None,
            "success_rate_ci95_low": lower, "success_rate_ci95_high": upper,
            "median_inference_ms": float(np.median(latency)) if latency else None,
            "mean_episode_steps": float(np.mean([len(item["actions"]) for item in episodes])) if episodes else None,
        })
    return rows

def _group_figures(records, episode_map, run_rows, root: Path) -> list[str]:
    plt = _plot_backend()
    omitted = []
    labels = [row["run_id"][-14:] for row in run_rows]
    rates = [row["success_rate"] if row["success_rate"] is not None else 0.0 for row in run_rows]
    lower = [rate - (row["success_rate_ci95_low"] or rate) for rate, row in zip(rates, run_rows)]
    upper = [(row["success_rate_ci95_high"] or rate) - rate for rate, row in zip(rates, run_rows)]
    figure, axis = plt.subplots(figsize=(max(8, len(records) * 1.1), 5))
    axis.bar(range(len(records)), rates, yerr=[lower, upper], capsize=4, color="#155eef")
    axis.set(title="Success comparison with 95% Wilson intervals", xlabel="Run", ylabel="Success rate", ylim=(0, 1))
    axis.set_xticks(range(len(records)), labels, rotation=35, ha="right")
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / "success-comparison")

    task_ids = sorted({episode["task_id"] for episodes in episode_map.values() for episode in episodes})
    matrix = np.full((len(records), len(task_ids)), np.nan)
    for row_index, record in enumerate(records):
        for column_index, task_id in enumerate(task_ids):
            selected = [item for item in episode_map[record["run_id"]] if item["task_id"] == task_id]
            if selected:
                matrix[row_index, column_index] = sum(item["success"] for item in selected) / len(selected)
    figure, axis = plt.subplots(figsize=(max(8, len(task_ids) * .8), max(4, len(records) * .55)))
    image = axis.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    axis.set(title="Task success heatmap", xlabel="Task", ylabel="Run")
    axis.set_xticks(range(len(task_ids)), [value[-15:] for value in task_ids], rotation=35, ha="right")
    axis.set_yticks(range(len(records)), labels)
    figure.colorbar(image, ax=axis, label="Success rate")
    _save_figure(figure, root / "task-success-heatmap")

    latency = [[value for item in episode_map[record["run_id"]] for value in item["inference_ms"]] for record in records]
    available = [(label, values) for label, values in zip(labels, latency) if values]
    figure, axis = plt.subplots(figsize=(max(8, len(available) * 1.1), 5))
    if available:
        axis.boxplot([values for _, values in available], tick_labels=[label for label, _ in available], showfliers=True)
    axis.set(title="Inference latency comparison", xlabel="Run", ylabel="Duration (ms)")
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=.25)
    _save_figure(figure, root / "inference-latency-boxplots")

    figure, axis = plt.subplots(figsize=(8, 5))
    for label, values in available:
        ordered = np.sort(values)
        axis.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), where="post", label=label)
    if available:
        axis.legend(fontsize=8)
    axis.set(title="Inference latency ECDF", xlabel="Duration (ms)", ylabel="Cumulative probability", ylim=(0, 1))
    axis.grid(alpha=.25)
    _save_figure(figure, root / "inference-latency-ecdf")

    figure, axis = plt.subplots(figsize=(8, 5))
    for row in run_rows:
        if row["median_inference_ms"] is not None and row["success_rate"] is not None:
            axis.scatter(row["median_inference_ms"], row["success_rate"], label=row["run_id"][-14:])
    if any(row["median_inference_ms"] is not None for row in run_rows):
        axis.legend(fontsize=8)
    axis.set(title="Success-latency trade-off", xlabel="Median inference latency (ms)", ylabel="Success rate", ylim=(0, 1))
    axis.grid(alpha=.25)
    _save_figure(figure, root / "success-latency-pareto")

    statuses = sorted({item["terminal_status"] for episodes in episode_map.values() for item in episodes})
    figure, axis = plt.subplots(figsize=(max(8, len(records) * 1.1), 5))
    bottom = np.zeros(len(records))
    for status in statuses:
        counts = [sum(item["terminal_status"] == status for item in episode_map[record["run_id"]]) for record in records]
        axis.bar(range(len(records)), counts, bottom=bottom, label=status)
        bottom += counts
    axis.set(title="Terminal outcome composition", xlabel="Run", ylabel="Episode count")
    axis.set_xticks(range(len(records)), labels, rotation=35, ha="right")
    axis.legend(fontsize=8)
    _save_figure(figure, root / "terminal-outcome-composition")

    trajectories = [
        (record["run_id"], item)
        for record in records for item in episode_map[record["run_id"]]
        if len(item["eef_positions"]) >= 2
    ]
    if trajectories:
        figure = plt.figure(figsize=(8, 7))
        axis = figure.add_subplot(111, projection="3d")
        for run_id, item in trajectories:
            values = np.asarray(item["eef_positions"])
            axis.plot(values[:, 0], values[:, 1], values[:, 2], alpha=.75, label=run_id[-8:])
        axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="End-effector trajectory comparison")
        _save_figure(figure, root / "eef-trajectories-3d")
    else:
        omitted.append("eef-trajectories-3d: canonical end-effector positions unavailable")
    action_metric_rows = _action_metric_rows([
        episode for record in records for episode in episode_map[record["run_id"]]
    ])
    _action_metric_boxplots(
        action_metric_rows, root, group_field="run_id", display_field="run_id",
        title="Canonical action metrics by run", filename="action-metrics-by-run",
    )
    _action_metric_boxplots(
        action_metric_rows, root, group_field="model_key", display_field="model_label",
        title="Canonical action metrics by model", filename="action-metrics-by-model",
    )
    return omitted


def render_isolated(record, stage: Path, *, episode_id=None, backend="auto"):
    backend = figure_backend(backend)
    episodes = _episode_data(record, episode_id)
    omitted = [_SVG_NOTE] if backend == "svg" else []
    template = ISOLATED_TEMPLATE
    episode_tables = stage / 'episodes' / 'tables'
    episode_figures = stage / 'episodes' / 'figures'
    for episode in episodes:
        key = episode['episode_key']
        _write_csv(episode_tables / f'{key}__statistics.csv', _episode_statistics(episode))
        _write_csv(episode_tables / f'{key}__timeseries.csv', _episode_timeseries(episode))
        _write_csv(episode_tables / f'{key}__action-metrics.csv', _action_metric_rows([episode]))
        if backend == "svg":
            omitted.extend(_episode_svg(episode, episode_figures))
        else:
            omitted.extend((f"{episode['episode_id']}: {value}" for value in _episode_figures(episode, episode_figures)))
            _episode_action_metric_figure(episode, episode_figures)
    if episode_id is None:
        overview_tables = stage / 'overview' / 'tables'
        overview_figures = stage / 'overview' / 'figures'
        _write_csv(overview_tables / 'episode-summary.csv', _episode_summary(episodes))
        _write_csv(overview_tables / 'descriptive-statistics.csv', _aggregate_statistics(episodes, scope='run', run_id=record['run_id']))
        _write_csv(overview_tables / 'metric-summary.csv', _metric_rows([record]))
        action_metric_rows = _action_metric_rows(episodes)
        _write_csv(overview_tables / 'action-metrics-by-episode.csv', action_metric_rows)
        action_metric_summary = _action_metric_summary(action_metric_rows, scope='run', group_fields=('run_id', 'model_key', 'model_label', 'checkpoint'))
        action_metric_summary.extend(_action_metric_summary(action_metric_rows, scope='task', group_fields=('run_id', 'model_key', 'model_label', 'checkpoint', 'task_id')))
        _write_csv(overview_tables / 'action-metrics-summary.csv', action_metric_summary)
        if backend == "svg":
            _svg_chart(overview_figures, "episode-outcomes", "Episode outcomes", "episode_outcomes", episodes)
        else:
            omitted.extend(_run_overview_figures(record, episodes, overview_figures))
    metadata = {'schema_version': EXPORT_METADATA_SCHEMA, 'export_type': 'isolated', 'source': {'run': record['run_id'], 'episodes': [item['episode_id'] for item in episodes], 'scope': 'episode' if episode_id is not None else 'run', 'canonical_integrity_sha256': record['integrity_sha256']}, 'experiment': record['identity']['experiment'], 'model': record['identity']['model'], 'checkpoint': record['identity']['checkpoint'], 'config': record['configuration'], 'template': {'id': template, 'engine_version': EXPORT_ENGINE_VERSION}, 'datetime': {'source_run_created_utc': record['created_at_utc'], 'exported_at_utc': _utc_now()}, 'omitted_figures': omitted}
    metadata["figure_backend"] = backend
    _write_csv(stage / 'recorded-metrics.csv', _recorded_metric_rows([record]))
    metadata['metric_compatibility'] = record.get('metric_compatibility', [])
    (stage / 'index.html').write_text(render_isolated_index(stage, category='evaluate', metadata=metadata), encoding='utf-8')
    _atomic_json(stage / 'metadata.json', metadata)


def render_grouped(records, stage: Path, *, group_name, experiment_scope=True, backend="auto"):
    backend = figure_backend(backend)
    template = GROUPED_TEMPLATE
    selection = {'mode': 'manual', 'run_ids': [record['run_id'] for record in records]}
    episode_map = {record['run_id']: _episode_data(record) for record in records}
    task_sets = {run_id: {str(row['task_id']) for row in episodes} for run_id, episodes in episode_map.items()}
    shared_tasks = set.intersection(*task_sets.values()) if task_sets else set()
    metric_conflicts = _incompatible_metrics(records, shared_tasks) if shared_tasks else []
    suites = sorted({record['suite'] for record in records})
    if not experiment_scope:
        if len(suites) > 1:
            raise ArtifactError(f'grouped export spans incompatible benchmark suites: {suites}')
        _validate_metric_compatibility(records)
        comparison_status = 'comparable'
        comparison_tasks = sorted(set.union(*task_sets.values())) if task_sets else []
        comparison_map = episode_map
    else:
        comparison_status = 'different_benchmark_suites' if len(suites) > 1 else 'no_shared_tasks' if not shared_tasks else 'incompatible_metrics' if metric_conflicts else 'comparable'
        comparison_tasks = sorted(shared_tasks) if comparison_status == 'comparable' else []
        comparison_map = {run_id: [row for row in episodes if row['task_id'] in comparison_tasks] for run_id, episodes in episode_map.items()}
    run_rows = _run_summary(records, episode_map)
    tables, figures = (stage / 'tables', stage / 'figures')
    _write_csv(tables / 'run-summary.csv', run_rows)
    _write_csv(tables / 'episode-summary.csv', [row for record in records for row in _episode_summary(episode_map[record['run_id']])])
    if experiment_scope:
        all_tasks = sorted(set.union(*task_sets.values())) if task_sets else []
        _write_csv(tables / 'task-coverage.csv', [{'run_id': record['run_id'], 'task_id': task_id, 'episode_count': sum((row['task_id'] == task_id for row in episode_map[record['run_id']])), 'included_in_comparison': task_id in comparison_tasks} for record in records for task_id in all_tasks])
        if comparison_status == 'comparable':
            _write_csv(tables / 'comparison-summary.csv', _run_summary(records, comparison_map))
    run_statistics = [row for record in records for row in _aggregate_statistics(episode_map[record['run_id']], scope='run', run_id=record['run_id'])]
    group_statistics = _aggregate_statistics([episode for record in records for episode in comparison_map[record['run_id']]], scope='group', group_name=group_name) if comparison_status == 'comparable' else []
    _write_csv(tables / 'descriptive-statistics.csv', run_statistics + group_statistics)
    _write_csv(tables / 'metric-summary.csv', _metric_rows(records))
    action_metric_rows = _action_metric_rows([episode for record in records for episode in episode_map[record['run_id']]])
    _write_csv(tables / 'action-metrics-by-episode.csv', action_metric_rows)
    action_metric_summary = _action_metric_summary(action_metric_rows, scope='run', group_fields=('run_id', 'model_key', 'model_label', 'checkpoint'))
    comparable_action_rows = _action_metric_rows([episode for record in records for episode in comparison_map[record['run_id']]]) if comparison_status == 'comparable' else []
    action_metric_summary.extend(_action_metric_summary(comparable_action_rows, scope='model', group_fields=('model_key', 'model_label', 'checkpoint')))
    action_metric_summary.extend(_action_metric_summary(comparable_action_rows, scope='group'))
    _write_csv(tables / 'action-metrics-summary.csv', action_metric_summary)
    if comparison_status != "comparable":
        omitted = [f"comparison figures omitted: {comparison_status}"]
    elif backend == "svg":
        omitted = [_SVG_NOTE]
        for run_id, episodes in comparison_map.items():
            _svg_chart(figures, f"{safe_key(run_id)}__episode-outcomes",
                       f"Outcomes · {run_id[-16:]}", "episode_outcomes", episodes)
    else:
        omitted = _group_figures(records, comparison_map, _run_summary(records, comparison_map), figures)
    model_identities = []
    checkpoint_identities = []
    for record in records:
        if record['identity']['model'] not in model_identities:
            model_identities.append(record['identity']['model'])
        if record['identity']['checkpoint'] not in checkpoint_identities:
            checkpoint_identities.append(record['identity']['checkpoint'])
    metadata = {'schema_version': EXPORT_METADATA_SCHEMA, 'export_type': 'grouped', 'source': {'group': group_name, 'runs': [record['run_id'] for record in records], 'selection': selection, 'canonical_integrity': {record['run_id']: record['integrity_sha256'] for record in records}}, 'experiment': [record['identity']['experiment'] for record in records], 'model': model_identities, 'checkpoint': checkpoint_identities, 'comparison': {'status': comparison_status, 'shared_task_ids': sorted(shared_tasks), 'compared_task_ids': comparison_tasks, 'task_ids_by_run': {run_id: sorted(tasks) for run_id, tasks in task_sets.items()}, 'incompatible_metric_ids': metric_conflicts, 'benchmark_suites': suites, 'comparison_basis': 'shared task IDs and compatible metric schemas'}, 'config': {'selection': selection, 'sources': {record['run_id']: record['configuration'] for record in records}}, 'template': {'id': template, 'engine_version': EXPORT_ENGINE_VERSION}, 'datetime': {'exported_at_utc': _utc_now()}, 'omitted_figures': omitted}
    metadata["figure_backend"] = backend
    _write_csv(stage / 'recorded-metrics.csv', _recorded_metric_rows(records))
    metadata['metric_compatibility'] = {record['run_id']: record.get('metric_compatibility', []) for record in records}
    summary = build_evaluation_comparison(stage, metadata, models={record['run_id']: record['model'] for record in records}, labels={record['run_id']: _model_columns(record)['model_label'] for record in records})
    _atomic_json(stage / 'quick-comparison.json', summary)
    (stage / 'index.html').write_text(render_isolated_index(stage, category='evaluate', metadata=metadata, comparison_summary=summary), encoding='utf-8')
    _atomic_json(stage / 'metadata.json', metadata)


def _recorded_metric_rows(records):
    return [{"run_id": record["run_id"], **dict(metric)}
            for record in records for metric in record.get("recorded_metric_results", [])]

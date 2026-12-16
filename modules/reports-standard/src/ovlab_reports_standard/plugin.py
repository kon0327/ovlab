"""Standard-library-only declarations and configuration for standard reports."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import importlib.resources
import math
import re

from ovlab_report_sdk.plugin import (
    AssetDefinition, ReportDefinition, ReportMetricRequirement, ReportModule,
    ReportModuleValidationError, ReportProfile,
)


_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SECTIONS = (
    "overview", "episode_results", "task_metrics", "action_metrics",
    "system_metrics", "action_trajectories", "latency", "videos", "provenance",
)
_BUILDERS = (
    "action_timeseries", "latency_distribution", "episode_outcomes",
    "vram_timeseries", "estimated_compute_timeseries",
)
_OPTIONS = ("show_units", "show_unavailable", "include_raw_provenance")
_FIGURE_BACKENDS = ("auto", "matplotlib", "svg")
_PRESENTATION = {
    "schema_version": "ovlab.report-profile/v1",
    "id": "standard",
    "template": "benchmark/task-v1",
    "sections": list(_SECTIONS),
    "charts": [
        {"id": "action_components", "builder": "action_timeseries"},
        {"id": "inference_latency", "builder": "latency_distribution"},
        {"id": "vram_tracking", "builder": "vram_timeseries"},
        {"id": "estimated_compute", "builder": "estimated_compute_timeseries"},
        {"id": "episode_outcomes", "builder": "episode_outcomes"},
    ],
    "options": {"show_units": True, "show_unavailable": True, "include_raw_provenance": False},
}
_METRICS = (
    ("task.success", "boolean", ("episode", "task")),
    ("task.success_rate", "ratio", ("task",)),
    ("action.variance", "action_unit_squared", ("episode", "task")),
    ("action.smoothness_1", "action_unit/control_step", ("episode", "task")),
    ("action.smoothness_2", "action_unit/control_step^2", ("episode", "task")),
    ("failure.invalid_prediction_rate", "ratio", ("episode", "task")),
    ("failure.action_modification_rate", "ratio", ("episode", "task")),
    ("failure.repeated_no_op_rate", "ratio", ("episode", "task")),
    ("failure.gripper_flicker_rate", "ratio", ("episode", "task")),
    ("failure.collision_rate", "ratio", ("episode", "task")),
    ("system.inference_latency", "ms", ("episode", "task")),
    ("episode.length", "control_step", ("episode", "task")),
    ("system.control_frequency", "Hz", ("episode", "task")),
)
_KEY_SOURCES = {
    "evaluate": {"plan.json", "connection.json", "report.json"},
    "train": {"training-plan.json", "result.json", "manifest.json", "data-flow.json"},
}
_KEY_STAGES = {"inputs", "representation", "policy", "outputs", "result"}
_DOTTED = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\Z")


def _error(path, message):
    raise ReportModuleValidationError(f"{path} {message}")


def _plain(value, path):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            _error(path, "keys must be strings")
        return {key: _plain(item, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item, path) for item in value]
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    _error(path, "must contain finite JSON values")


def _optional_text(value, path, *, identifier=False):
    if value is None:
        return None
    if (not isinstance(value, str) or not value.strip() or len(value) > 512
            or any(ord(character) < 32 for character in value)):
        _error(path, "must be a non-empty bounded string or null")
    if identifier and _IDENTIFIER.fullmatch(value) is None:
        _error(path, "must be a portable identifier or null")
    return value


def _key_parameters(value, mode, path):
    """Validate declarative lookups without importing canonical/runtime readers."""
    document = _plain(value, path)
    if (not isinstance(document, dict) or set(document) != {"schema_version", "mode", "groups"}
            or document.get("schema_version") != "ovlab.key-parameters/v1" or document.get("mode") != mode):
        _error(path, f"must use ovlab.key-parameters/v1 and mode {mode}")
    groups = document["groups"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= len(_KEY_STAGES):
        _error(path, "groups must contain between one and five distinct stages")
    stages, labels = set(), set()
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"title", "stage", "items"}:
            _error(path, "groups must contain title, stage and items")
        title, stage, items = group["title"], group["stage"], group["items"]
        if (not isinstance(title, str) or not title.strip() or not isinstance(stage, str)
                or stage not in _KEY_STAGES or stage in stages):
            _error(path, "groups require a title and distinct supported stage")
        stages.add(stage)
        if not isinstance(items, list) or not 1 <= len(items) <= 100:
            _error(path, "each group requires between one and 100 items")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"label", "sources"}:
                _error(path, "items must contain label and sources")
            label, sources = item["label"], item["sources"]
            if not isinstance(label, str) or not label.strip() or label in labels:
                _error(path, "item labels must be non-empty and unique")
            labels.add(label)
            if not isinstance(sources, list) or not 1 <= len(sources) <= 20:
                _error(path, "each item requires between one and 20 source lookups")
            for source in sources:
                if (not isinstance(source, dict) or set(source) != {"source", "path"}
                        or not isinstance(source.get("source"), str) or source["source"] not in _KEY_SOURCES[mode]
                        or not isinstance(source.get("path"), str) or _DOTTED.fullmatch(source["path"]) is None):
                    _error(path, f"contains an unsupported {mode} source or dotted path")
    return document


def _presentation(value, path):
    if not isinstance(value, Mapping) or set(value) - {*_PRESENTATION, "key_parameters"}:
        _error(path, "contains unsupported presentation settings")
    document = {**deepcopy(_PRESENTATION), **_plain(value, path)}
    for field in ("schema_version", "id", "template"):
        if document[field] != _PRESENTATION[field]:
            _error(f"{path}.{field}", f"must equal {_PRESENTATION[field]!r}")
    sections = document["sections"]
    if (not isinstance(sections, list) or not sections or any(not isinstance(item, str) for item in sections)
            or len(set(sections)) != len(sections) or any(item not in _SECTIONS for item in sections)):
        _error(f"{path}.sections", "must contain unique supported sections")
    charts = document["charts"]
    if not isinstance(charts, list):
        _error(f"{path}.charts", "must be a list")
    seen = set()
    for chart in charts:
        if (not isinstance(chart, dict) or set(chart) != {"id", "builder"}
                or not isinstance(chart.get("id"), str) or _IDENTIFIER.fullmatch(chart["id"]) is None
                or chart["id"] in seen or chart.get("builder") not in _BUILDERS):
            _error(f"{path}.charts", "requires unique portable IDs and supported builders")
        seen.add(chart["id"])
    options = document["options"]
    if not isinstance(options, Mapping) or set(options) - set(_OPTIONS):
        _error(f"{path}.options", "contains unsupported options")
    options = {**_PRESENTATION["options"], **options}
    if any(type(value) is not bool for value in options.values()):
        _error(f"{path}.options", "must contain booleans")
    document["options"] = options
    if "key_parameters" in document:
        document["key_parameters"] = _key_parameters(document["key_parameters"], "evaluate", f"{path}.key_parameters")
    return document


def _assets():
    root = importlib.resources.files("ovlab_reports_standard").joinpath("report_assets")
    rows = []

    def visit(directory, prefix):
        for child in sorted(directory.iterdir(), key=lambda item: item.name):
            path = f"{prefix}/{child.name}"
            if child.is_dir():
                visit(child, path)
            elif child.is_file():
                rows.append(AssetDefinition(path, hashlib.sha256(child.read_bytes()).hexdigest()))

    visit(root, "report_assets")
    return tuple(rows)


class StandardReportModule(ReportModule):
    """Render recorded scientific results through the independent report SDK."""

    def describe(self):
        return ReportDefinition(
            report_id="standard",
            display_name="Standard recorded-evidence reports",
            description="Evaluation, training, grouped exports and workflow overview from recorded evidence.",
            canonical_schemas=("ovlab-run/1.0.0", "ovlab-report/1.0.0", "1.0.0", "ovlab.training-run/v1"),
            run_categories=("evaluate", "train"),
            profiles=(ReportProfile("standard", "Standard offline evidence and export presentation."),),
            metric_requirements=tuple(ReportMetricRequirement(metric, ("1.0.0",), unit, scopes, required=False)
                                      for metric, unit, scopes in _METRICS),
            assets=_assets(),
            output_kinds=("html", "isolated", "grouped", "overview"),
            config_schema={
                "type": "object", "additionalProperties": False,
                "properties": {
                    "task_id": {"type": ["string", "null"], "maxLength": 512},
                    "episode_id": {"type": ["string", "null"], "maxLength": 512},
                    "group_name": {"type": ["string", "null"], "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]*$"},
                    "comparison_mode": {"enum": ["experiment", "standalone"]},
                    "figure_backend": {"enum": list(_FIGURE_BACKENDS)},
                    "presentation": {"type": "object"},
                    "training_key_parameters": {"type": ["object", "null"]},
                },
            },
        )

    def normalize_config(self, document, path):
        allowed = {"task_id", "episode_id", "group_name", "comparison_mode", "presentation", "training_key_parameters", "figure_backend"}
        if not isinstance(document, Mapping) or set(document) - allowed:
            _error(path, "contains unsupported report settings")
        mode = document.get("comparison_mode", "experiment")
        if not isinstance(mode, str) or mode not in {"experiment", "standalone"}:
            _error(f"{path}.comparison_mode", "must be experiment or standalone")
        training = document.get("training_key_parameters")
        if document.get("figure_backend", "auto") not in _FIGURE_BACKENDS:
            _error(f"{path}.figure_backend", "must be auto, matplotlib or svg")
        return {
            **({"figure_backend": document["figure_backend"]} if "figure_backend" in document else {}),
            "task_id": _optional_text(document.get("task_id"), f"{path}.task_id"),
            "episode_id": _optional_text(document.get("episode_id"), f"{path}.episode_id"),
            "group_name": _optional_text(document.get("group_name"), f"{path}.group_name", identifier=True),
            "comparison_mode": mode,
            "presentation": _presentation(document.get("presentation", {}), f"{path}.presentation"),
            "training_key_parameters": (None if training is None else _key_parameters(training, "train", f"{path}.training_key_parameters")),
        }

    def resolve_render_config(self, request):
        if (request.config.get("figure_backend", "auto") != "auto"
                or not {"isolated", "grouped"}.intersection(request.output_kinds)
                or not any(view.category == "evaluate" for view in request.runs)):
            return request.config
        from .exports import figure_backend
        return {**request.config, "figure_backend": figure_backend("auto")}

    def render(self, request):
        from .runtime import render_standard

        return render_standard(request, self.normalize_config(request.config, "report settings"))


plugin = StandardReportModule()

"""Render selected standard presentations into an already-created staging tree.

There is no cache lookup, source acquisition, publication, canonical write or
scientific metric computation here. The caller seals and publishes the returned
relative inventory through the generic report publisher.
"""
from __future__ import annotations

from collections.abc import Mapping
import mimetypes
from pathlib import Path

from ovlab_report_sdk.plugin import ReportModuleCompatibilityError, ReportModuleValidationError
from ovlab_report_sdk.runtime import ReportFile, ReportOutput

def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _recorded_results(view):
    return [_plain(result) for result in view.metric_results]


from .contracts import metric_compatibility as _metric_compatibility


def _evaluation_model(view, source, settings):
    from .unified_reports import evaluation_model

    model = evaluation_model(source, settings["presentation"], task_id=settings["task_id"])
    results = _recorded_results(view)
    if settings["task_id"] is not None:
        selected_tasks = {str(task["task_id"]) for task in model["tasks"]}
        results = [metric for metric in results if metric.get("task_id") in selected_tasks]
    model["recorded_metric_results"] = results
    model["metric_compatibility"] = _metric_compatibility(results)
    return model


def _render_one(kind, views, stage, settings, context, *, artifact_prefix=""):
    if settings["task_id"] is not None and kind != "html":
        raise ReportModuleCompatibilityError("Task selection requires the html output kind")
    if settings["episode_id"] is not None and kind != "isolated":
        raise ReportModuleCompatibilityError("Episode selection requires the isolated output kind")
    if kind == "overview":
        from .workflow_overview import render_workflow_overview
        render_workflow_overview(stage, context, artifact_prefix=artifact_prefix)
        return
    if not views:
        raise ReportModuleCompatibilityError(f"{kind} requires a canonical run")
    categories = {view.category for view in views}
    if len(categories) != 1:
        raise ReportModuleCompatibilityError("Training and evaluation inputs require separate reports and comparisons")
    training = next(iter(categories)) == "train"
    if kind in {"html", "isolated"} and len(views) != 1:
        raise ReportModuleCompatibilityError(f"{kind} requires exactly one canonical run; use grouped for a comparison")
    if kind == "grouped" and len(views) < 2:
        raise ReportModuleCompatibilityError("Grouped reports require at least two distinct canonical runs")
    if training and (settings["task_id"] is not None or settings["episode_id"] is not None):
        raise ReportModuleCompatibilityError("Task and episode selection applies to evaluation traces")
    if kind == "html":
        from ovlab_runner.evidence import EvaluationEvidence, TrainingEvidence
        from .interactive import render_dashboard
        if training:
            from .unified_reports import training_model
            source = TrainingEvidence(views[0].root)
            model = training_model(source, key_parameters=settings["training_key_parameters"])
            model["recorded_metric_results"] = _recorded_results(views[0])
        else:
            source = EvaluationEvidence(views[0].root, allow_partial=True)
            model = _evaluation_model(views[0], source, settings)
        render_dashboard(source, stage, model, training=training, manifest_prefix=artifact_prefix)
    elif training:
        from .training_exports import training_record, render_grouped, render_isolated
        records = [training_record(view.root, key_parameters=settings["training_key_parameters"]) for view in views]
        if kind == "isolated":
            render_isolated(records[0], stage)
        else:
            render_grouped(records, stage, group_name=settings["group_name"] or "comparison")
    else:
        from .exports import _source_record, render_grouped, render_isolated
        records = [_source_record(view.root) for view in views]
        for view, record in zip(views, records):
            record["recorded_metric_results"] = _recorded_results(view)
            if settings["episode_id"] is not None:
                record["recorded_metric_results"] = [metric for metric in record["recorded_metric_results"]
                    if metric.get("scope") == "episode" and metric.get("episode_id") == settings["episode_id"]]
            record["metric_compatibility"] = _metric_compatibility(record["recorded_metric_results"])
        if kind == "isolated":
            render_isolated(records[0], stage, episode_id=settings["episode_id"],
                            backend=settings.get("figure_backend", "auto"))
        else:
            render_grouped(records, stage, group_name=settings["group_name"] or "comparison",
                           backend=settings.get("figure_backend", "auto"),
                           experiment_scope=settings["comparison_mode"] == "experiment")
    overview_href = context.get("overview_href")
    if overview_href is not None:
        from .report_views import add_navigation, safe_href
        href = safe_href(overview_href)
        for page in stage.rglob("*.html"):
            # A task page is two levels deeper than the artifact entry point.
            prefix = "../" * len(page.relative_to(stage).parent.parts)
            page.write_text(add_navigation(page.read_text(encoding="utf-8"), prefix + artifact_prefix + href), encoding="utf-8")


def render_standard(request, settings):
    if request.profile_id != "standard":
        raise ReportModuleCompatibilityError("The standard report provider requires profile 'standard'")
    allowed = {"html", "isolated", "grouped", "overview"}
    if not set(request.output_kinds) <= allowed:
        raise ReportModuleCompatibilityError("Unsupported standard report output kind")
    stage = Path(request.staging)
    if any(stage.iterdir()):
        raise ReportModuleValidationError("Standard report rendering requires an empty core-created staging directory")
    views = tuple(sorted(request.runs, key=lambda view: (view.category, view.run_id)))
    context = _plain(getattr(request, "context", {}))
    if not isinstance(context, dict):
        raise ReportModuleValidationError("Report context must be a mapping")
    # SDK request context carries structural selectors independently of this
    # module's authoring schema. Other report modules can handle the same request
    # without accepting standard-provider configuration keys.
    settings = dict(settings)
    selection = context.get("selection", {})
    if not isinstance(selection, dict) or set(selection) - {"task_id", "episode_id"}:
        raise ReportModuleValidationError("Report selection context is invalid")
    for key, value in selection.items():
        if value is not None and (not isinstance(value, str) or not value):
            raise ReportModuleValidationError("Report selectors must be nonempty canonical identifiers")
        settings[key] = value
    comparison = context.get("comparison", {})
    if not isinstance(comparison, dict) or set(comparison) - {"name", "scope"}:
        raise ReportModuleValidationError("Report comparison context is invalid")
    if comparison:
        settings["group_name"] = comparison.get("name", settings["group_name"])
        settings["comparison_mode"] = comparison.get("scope", settings["comparison_mode"])
        if settings["comparison_mode"] not in {"experiment", "standalone"}:
            raise ReportModuleValidationError("Report comparison scope is invalid")
    for kind in request.output_kinds:
        output = stage if len(request.output_kinds) == 1 else stage / kind
        if output != stage:
            output.mkdir()
        _render_one(kind, views, output, settings, context, artifact_prefix="../" if output != stage else "")
    files = []
    for path in sorted(stage.rglob("*")):
        if path.is_symlink():
            raise ReportModuleValidationError("Standard report output cannot contain symbolic links")
        if path.is_file():
            relative = path.relative_to(stage).as_posix()
            media_type = mimetypes.guess_type(relative)[0] or "application/octet-stream"
            files.append(ReportFile(relative, media_type))
    return ReportOutput(tuple(files))

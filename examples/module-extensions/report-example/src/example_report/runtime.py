"""Serialize already recorded results without recomputing their values."""

from collections.abc import Mapping
import json

from ovlab_report_sdk.runtime import ReportFile, ReportOutput


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def render_summary(request, settings):
    if request.profile_id != "summary" or tuple(request.output_kinds) != ("json",):
        raise ValueError("example summary requires profile summary and JSON output")
    runs = [
        {"run_id": view.run_id, "category": view.category,
         "canonical_schema": view.schema_version,
         "metric_results": [_plain(item) for item in view.metric_results]}
        for view in request.runs
    ]
    document = {"schema_version": "example.metric-summary/v1", "title": settings["title"], "runs": runs}
    target = request.staging / "summary.json"
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(document, sort_keys=True, indent=settings["indent"], allow_nan=False) + "\n")
    return ReportOutput(files=(ReportFile("summary.json", "application/json"),))

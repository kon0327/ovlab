"""Complete evaluation and training presentation models, without publication."""
from __future__ import annotations

from .derived import CHART_BUILDERS, _chart_axes, _chart_statistics, build_report_model
from .training_derived import _chart_model, build_training_performance_model

def evaluation_model(source, presentation, *, task_id=None):
    """Use the presentation normalized by StandardReportModule.render."""
    model = build_report_model(source, scope_task_id=task_id, key_parameters=presentation.get("key_parameters"))
    model["charts"] = [{
        **chart,
        "builder_version": CHART_BUILDERS[chart["builder"]],
        "axes": _chart_axes(chart["builder"]),
        "statistics": _chart_statistics(chart["builder"], model),
        "rendering": "interactive full-series chart; evidence remains accessible on demand",
    } for chart in presentation["charts"]]
    return model


def training_model(source, *, key_parameters=None):
    model = build_training_performance_model(source, key_parameters=key_parameters)
    chart_model = _chart_model(model)
    model["charts"] = {
        name: _chart_statistics(builder, chart_model)
        for name, builder in (("vram_tracking", "vram_timeseries"),
                              ("estimated_compute", "estimated_compute_timeseries"))
    }
    return model

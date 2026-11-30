"""Present recorded evidence using only the SDK and the standard library."""

from collections.abc import Mapping
import html
import json

from ovlab_report_sdk.runtime import ReportFile, ReportOutput


_OUTPUT_KINDS = {"json", "html", "isolated"}


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def render_summary(request, settings):
    if (request.profile_id != "summary" or len(request.output_kinds) != 1
            or request.output_kinds[0] not in _OUTPUT_KINDS):
        raise ValueError("example summary requires profile summary and one of json, html or isolated")
    selection = request.context.get("selection", {})
    if not isinstance(selection, Mapping) or set(selection) - {"task_id", "episode_id"}:
        raise ValueError("example summary received an unsupported selection")
    if any(value is not None and (not isinstance(value, str) or not value)
           for value in selection.values()):
        raise ValueError("example task/episode selectors must be nonempty strings")
    if selection and any(view.category != "evaluate" for view in request.runs):
        raise ValueError("example task/episode selectors require evaluation inputs")
    runs = []
    for view in request.runs:
        results = [_plain(item) for item in view.metric_results]
        for field in ("task_id", "episode_id"):
            if selection.get(field) is not None:
                results = [row for row in results if row.get(field) == selection[field]]
        runs.append({"run_id": view.run_id, "category": view.category,
                     "canonical_schema": view.schema_version, "metric_results": results})
    document = {"schema_version": "example.metric-summary/v1", "title": settings["title"],
                "selection": _plain(selection), "runs": runs}
    payload = json.dumps(document, sort_keys=True, indent=settings["indent"], allow_nan=False) + "\n"
    with (request.staging / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(payload)
    files = [ReportFile("summary.json", "application/json")]
    if request.output_kinds[0] != "json":
        title = html.escape(settings["title"], quote=True)
        page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                f'<title>{title}</title></head><body><h1>{title}</h1>'
                '<p>Recorded results; no metric is recomputed.</p>'
                '<a href="summary.json">Download recorded summary</a>'
                f'<pre>{html.escape(payload, quote=True)}</pre></body></html>\n')
        with (request.staging / "index.html").open("x", encoding="utf-8") as stream:
            stream.write(page)
        files.append(ReportFile("index.html", "text/html"))
    return ReportOutput(files=tuple(files))

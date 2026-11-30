"""Read-only recorded-result presentation with no concrete metric dependency."""

from collections.abc import Mapping

from ovlab_report_sdk.plugin import ReportDefinition, ReportModule, ReportProfile


class SummaryModule(ReportModule):
    def describe(self):
        return ReportDefinition(
            report_id="example.summary",
            display_name="Recorded metric summary",
            description="JSON and browser presentation of recorded evaluation or training results.",
            canonical_schemas=("ovlab-run/1.0.0", "ovlab.training-run/v1"),
            run_categories=("evaluate", "train"),
            profiles=(ReportProfile("summary", "A compact summary of recorded results."),),
            output_kinds=("json", "html", "isolated"),
            config_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "title": {"type": "string", "minLength": 1, "maxLength": 256},
                    "indent": {"type": "integer", "minimum": 0, "maximum": 8},
                },
            },
        )

    def normalize_config(self, document: Mapping, path: str):
        if not isinstance(document, Mapping) or set(document) - {"title", "indent"}:
            raise ValueError(f"{path}: expected only title and indent settings")
        title = document.get("title", "Recorded metric summary")
        indent = document.get("indent", 2)
        if not isinstance(title, str) or not title.strip() or len(title) > 256:
            raise ValueError(f"{path}.title must contain between 1 and 256 characters")
        if isinstance(indent, bool) or not isinstance(indent, int) or not 0 <= indent <= 8:
            raise ValueError(f"{path}.indent must be an integer between 0 and 8")
        return {"title": title.strip(), "indent": indent}

    def render(self, request):
        from .runtime import render_summary

        return render_summary(request, self.normalize_config(request.config, "report settings"))


plugin = SummaryModule()

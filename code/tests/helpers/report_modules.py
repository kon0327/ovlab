"""Test fixtures using the selected report SDK and the production publisher.

These convenience methods prepare canonical views and do not implement report
rendering, cache identities, publication, integrity or comparison algorithms.
"""
from pathlib import Path

from ovlab_benchctl.application import OvlabApplication
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.report_runtime import publication_identity
from ovlab_benchctl.report_selection import resolve_report_selection
from ovlab_benchctl.report_settings import ReportSelection, plain
from ovlab_benchctl.run_references import resolve_run_reference_tree
from ovlab_runner.canonical_readers import open_evaluation_run, open_training_run
from ovlab_runner.report_publication import ReportPublisher
from ovlab_runner.report_verification import verify_report_bundle

ROOT = Path(__file__).resolve().parents[3]
STANDARD_CONFIG = "module://reports-standard/report/default.yaml"


def standard_selection(settings=None):
    catalog = ExtensionCatalog(ROOT, document={"schema_version": "ovlab.extensions/v1", "projects": {
        "reports-standard": {"source": {"kind": "local", "path": str(ROOT / "modules/reports-standard")}}}})
    selected = resolve_report_selection(STANDARD_CONFIG, ROOT, catalog=catalog)
    if settings:
        from ovlab_reports_standard.plugin import plugin
        configured = plugin.normalize_config({**plain(selected.settings), **settings}, "test report settings")
        selected = ReportSelection(selected.provider, selected.profile, configured,
                                   selected.definition, selected.selected_lock)
    return selected


def report_application(data_root, **environment):
    return OvlabApplication(ROOT, environment={"OVLAB_DATA_ROOT": str(data_root),
        "OVLAB_REPORT_CONFIG": STANDARD_CONFIG, **environment})


class ReportFixture:
    """Create SDK requests for the real renderer and generic publisher."""
    def __init__(self, runs, output, *, category="evaluate", settings=None):
        self.runs, self.output, self.category = Path(runs), Path(output), category
        self.settings = dict(settings or {})
        self.published = {}

    def resolve_run(self, reference):
        # Presentation unit fixtures may pass the containing directory directly;
        # production CLI category/scoping resolution is tested separately.
        candidate = self.runs / reference
        if (candidate.parent == self.runs and not candidate.is_symlink()
                and (candidate / ("training-plan.json" if self.category == "train" else "manifest.started.json")).is_file()):
            return candidate
        return resolve_run_reference_tree(self.runs, reference, category=self.category,
                                          label=f"{self.category} run").path

    def _view(self, path):
        return open_training_run(path) if self.category == "train" else open_evaluation_run(path, allow_partial=True)

    def _publish(self, paths, kind, name, settings=None):
        from ovlab_reports_standard.plugin import plugin
        selected = standard_selection({**self.settings, **dict(settings or {})})
        result = ReportPublisher(self.output).publish(plugin, {"runs": tuple(self._view(path) for path in paths),
            "profile_id": selected.profile, "config": selected.settings, "output_kinds": (kind,)},
            selection=publication_identity(selected), target_namespace=f"{kind}/{name}")
        result = {**result, "source_run_ids": [path.name for path in paths], "export_type": kind}
        self.published[(kind, name)] = Path(result["output"])
        return result

    def generate(self, reference, *, task_id=None):
        path = self.resolve_run(reference)
        return self._publish((path,), "html", path.name, {"task_id": task_id})

    def generate_isolated(self, reference, *, episode_id=None):
        path = self.resolve_run(reference)
        return self._publish((path,), "isolated", path.name, {"episode_id": episode_id})

    def generate_grouped(self, name, *, run_ids):
        if not run_ids:
            raise ValueError("explicit grouped run selection is empty")
        paths = tuple(sorted((self.resolve_run(reference) for reference in run_ids), key=lambda path: path.name))
        return self._publish(paths, "grouped", name, {"group_name": name})

    def verify(self, reference, name=None, *, build_id=None):
        kind = reference if name is not None else "html"
        name = reference if name is None else name
        target = self.published[(kind, name)]
        if build_id is not None:
            target = target.parent / build_id
        return verify_report_bundle(target)

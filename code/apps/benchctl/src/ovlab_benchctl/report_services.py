"""Selected report execution and renderer-free publication discovery.

Report configuration is an independent derived-output input. It never enters an
experiment's scientific lock or a model/benchmark execution bundle.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import re

from ovlab_core.experiment_scope import ExperimentScope

from .errors import ConfigCompatibilityError, ConfigReferenceError


class ConfigReportUnavailableError(ConfigReferenceError):
    """No recorded report exists; first publication may resolve explicit config."""


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _identifier(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is None:
        raise ConfigCompatibilityError(f"{label} must be a portable identifier")
    return value


def recorded_report_config(run_path):
    """Read only the explicit authoring reference; do not invent a provider."""
    from .strict_yaml import load
    path = Path(run_path) / "resolved_config.yaml"
    if path.is_file() and not path.is_symlink():
        document = load(path)
        reference = document.get("reporting", {}).get("config")
        if isinstance(reference, str) and reference:
            return reference
    return None


class ReportService:
    def __init__(self, app):
        self.app = app

    def selection(self, config=None):
        from .report_settings import ReportSelection
        from .report_selection import resolve_report_selection
        value = self.app.environment.get("OVLAB_REPORT_SELECTION")
        if value or self.app.environment.get("OVLAB_REPORT_EXECUTION"):
            from .report_runtime import selection_from_environment
            return selection_from_environment(self.app.environment)[0]
        reference = config or self.app.environment.get("OVLAB_REPORT_CONFIG")
        if not reference:
            raise ConfigReferenceError("select a report module configuration with --config or reporting.config")
        from .extensions import ExtensionCatalog
        return resolve_report_selection(reference, self.app.repository_root,
            catalog=ExtensionCatalog(self.app.repository_root, environment=self.app.environment))

    def execution(self):
        value = self.app.environment.get("OVLAB_REPORT_EXECUTION")
        if not value:
            return None
        from .report_execution import validate_report_execution
        try:
            return validate_report_execution(json.loads(value))
        except (ValueError, TypeError) as exc:
            raise ConfigCompatibilityError("invalid frozen report execution") from exc

    def publish_views(self, views, *, kind, name, category="evaluate", config=None,
                      settings=None, context=None, scope=None, output_root=None,
                      target_namespace=None):
        from ovlab_runner.report_publication import ReportPublisher
        from .report_runtime import publication_identity, selected_report_module
        _identifier(name, "report name")
        selected = self.selection(config)
        execution = self.execution()
        module = selected_report_module(selected, self.app.repository_root,
            environment=self.app.environment, execution=execution)
        _, _, exports = self.app._data_roots()
        root = Path(output_root) if output_root is not None else (
            scope.exports_root(exports, category) if scope is not None else exports / category)
        namespace = target_namespace or f"{kind}/{name}"
        configured = {**_plain(selected.settings), **dict(settings or {})}
        result = ReportPublisher(root).publish(module, {
            "runs": tuple(views), "profile_id": selected.profile,
            "config": configured, "output_kinds": (kind,),
        }, selection=publication_identity(selected, execution=execution),
           target_namespace=namespace, context=context or {})
        display = self.app.environment.get("OVLAB_EXPORTS_DISPLAY_ROOT")
        container = self.app.environment.get("OVLAB_EXPORTS_ROOT")
        if display and container and Path(result["output"]).is_relative_to(Path(container)):
            result = {**result, "output": str(Path(display) / Path(result["output"]).relative_to(Path(container)))}
        return {**result, "name": name, "profile_id": selected.profile,
                "provider": selected.provider, "export_type": kind,
                "source_run_ids": [view.run_id for view in views]}

    def publish_run(self, reference, *, category="evaluate", kind="html", config=None,
                    settings=None, context=None):
        from ovlab_runner.canonical_readers import open_evaluation_run, open_training_run
        selected = self.app._training_run(reference) if category == "train" else self.app._benchmark_run(reference)
        runs, _, _ = self.app._data_roots()
        scope = ExperimentScope.from_run_path(runs, selected.path, category) if selected.path.is_relative_to(runs) else None
        view = open_training_run(selected.path) if category == "train" else open_evaluation_run(selected.path)
        return self.publish_views((view,), kind=kind, name=selected.run_id, category=category,
            config=config or recorded_report_config(selected.path), settings=settings, context=context, scope=scope)

    def verify(self, *, category, kind, name, build_id=None, run_path=None):
        """Find an exact recorded manifest without loading a report provider."""
        from ovlab_runner.canonical_readers import read_json
        from ovlab_runner.report_verification import verify_report_bundle, verify_historical_report
        _identifier(name, "report name")
        if build_id is not None:
            _identifier(build_id, "report build")
        runs, _, exports = self.app._data_roots()
        scope = ExperimentScope.from_environment(self.app.environment)
        if run_path is not None and Path(run_path).is_relative_to(runs):
            scope = ExperimentScope.from_run_path(runs, Path(run_path), category)
        roots = [scope.exports_root(exports, category)] if scope is not None else [exports / category]
        namespaces = [root / kind / name for root in roots]
        if scope is None:
            namespaces += [path for path in exports.glob(f"*/{category}/**/{kind}/{name}") if path.is_dir()]
        targets = []
        for namespace in dict.fromkeys(namespaces):
            if build_id is not None:
                target = namespace / build_id
            elif (namespace / "latest.json").is_file():
                latest = read_json(namespace / "latest.json")
                target = namespace / _identifier(latest.get("build_id"), "recorded report build")
            else:
                continue
            if (target / "manifest.json").is_file():
                targets.append(target)
        if len(targets) > 1:
            raise ConfigReferenceError("report identity is ambiguous; select its experiment scope or exact build")
        if targets:
            target = targets[0]
            document = read_json(target / "manifest.json")
            sources = {}
            for item in document.get("identity_inputs", {}).get("canonical_sources", []):
                source = (target / item["source_root"]).resolve()
                allowed = (runs, self.app._model_data_root() / "training-runs")
                if not any(source.is_relative_to(root.resolve()) for root in allowed):
                    raise ConfigCompatibilityError("report canonical source is outside configured storage")
                sources[(item["category"], item["run_id"])] = source
            result = verify_report_bundle(target, source_roots=sources)
            return {**result, "name": name, "export_type": kind}
        # Historical verification reads only recorded manifests and inventories.
        # Current profiles/assets and provider factories are never consulted.
        families = ("interactive", "derived") if kind == "html" else (kind,)
        historical_roots = roots if scope is not None else [*roots, exports]
        candidates = []
        for base in historical_roots:
            for family in families:
                namespaces = [base / family / name]
                if category == "train":
                    namespaces.append(base / family / "training" / name)
                for namespace in namespaces:
                    pointers = list(namespace.glob("**/latest.json")) if build_id is None else []
                    if pointers:
                        for pointer in pointers:
                            value = read_json(pointer)
                            build = _identifier(value.get("build_id"), "historical report build")
                            candidates.append(pointer.parent / build / "manifest.json")
                    else:
                        candidates.extend(namespace.glob("**/manifest.json"))
                        candidates.extend(namespace.glob("**/metadata.json"))
        if scope is None:
            for family in families:
                candidates.extend(exports.glob(f"*/{category}/**/{family}/{name}/**/manifest.json"))
                candidates.extend(exports.glob(f"*/{category}/**/{family}/{name}/**/metadata.json"))
        selected_sources = {}
        if run_path is not None:
            selected_sources[(category, name)] = Path(run_path)
        else:
            roots_to_read = (runs, self.app._model_data_root() / "training-runs") if category == "train" else (runs,)
            for source_root in roots_to_read:
                for path in source_root.rglob("training-plan.json" if category == "train" else "plan.json"):
                    if not path.is_symlink():
                        selected_sources[(category, path.parent.name)] = path.parent
        valid = []
        for candidate in dict.fromkeys(candidates):
            if candidate.is_symlink() or not candidate.is_file():
                continue
            if build_id is not None and candidate.parent.name != build_id:
                continue
            document = read_json(candidate)
            if document.get("schema_version") in {
                "ovlab.report-manifest/v1", "ovlab.training-performance-report-manifest/v1",
                "ovlab.interactive-report/v1", "ovlab.export-metadata/v2", "ovlab.training-export/v1",
            }:
                valid.append((candidate, document))
        interactive = [item for item in valid if item[1]["schema_version"] == "ovlab.interactive-report/v1"]
        if kind == "html" and interactive:
            valid = interactive
        if not valid:
            raise ConfigReportUnavailableError("recorded report is unavailable; select a report config for first publication")
        if len(valid) != 1:
            raise ConfigReferenceError("historical report is ambiguous; select its exact --build")
        return verify_historical_report(valid[0][0].parent, source_roots=selected_sources)


class SelectedRunReporter:
    """Runner lifecycle adapter; selected presentation stays in its module."""
    def __init__(self, app, settings, runs_root):
        self.app, self.settings, self.runs_root = app, settings, Path(runs_root)

    def _run(self, run_id, *, isolated=False):
        from ovlab_runner.canonical_readers import open_evaluation_run
        service = ReportService(self.app)
        path = self.runs_root / str(run_id)
        view = open_evaluation_run(path, allow_partial=not isolated)
        runs, _, _ = self.app._data_roots()
        scope = ExperimentScope.from_run_path(runs, path, "evaluate") if path.is_relative_to(runs) else None
        return service.publish_views((view,), kind="isolated" if isolated else "html",
            name=str(run_id), config=self.settings.config, scope=scope)

    def task_finalized(self, run_id, task_id):
        if self.settings.enabled and self.settings.on_task_finalize:
            self._run(run_id)

    def run_finalized(self, run_id, status):
        if self.settings.enabled and self.settings.on_run_finalize:
            self._run(run_id)
        if status == "completed":
            self._run(run_id, isolated=True)

    def record_failure(self, run_id, scope, exc):
        from ovlab_core.artifact_identity import atomic_json
        _, _, exports = self.app._data_roots()
        directory = exports / "postprocessing-errors" / _identifier(str(run_id), "run ID")
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / f"{scope}.json", {"run_id": str(run_id), "scope": scope,
            "error": type(exc).__name__, "message": str(exc), "canonical_status_authoritative": True},
            exclusive=False)

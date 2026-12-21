"""Selected workflow reports and bounded child-artifact context.

Orchestration prepares finite snapshots and verified local links. Presentation is
owned by the explicitly selected module and publication by the generic core.
"""
from __future__ import annotations

from collections.abc import Mapping
import html
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import uuid
from urllib.parse import quote

from .errors import ConfigCompatibilityError, ConfigReferenceError


_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _atomic_json(path, value):
    from ovlab_runner.canonical_readers import canonical_bytes
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(canonical_bytes(value))
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _local_path(value, environment, category):
    if not isinstance(value, (str, Path)):
        return None
    path = Path(value).expanduser()
    display = environment.get(f"OVLAB_{category}_DISPLAY_ROOT")
    actual = environment.get(f"OVLAB_{category}_ROOT")
    if display and actual:
        display_root = Path(display).expanduser()
        if path.is_absolute() and path.is_relative_to(display_root):
            path = Path(actual).expanduser() / path.relative_to(display_root)
    return path


def _inside(root, candidate):
    if candidate is None:
        return None
    candidate = Path(candidate)
    if not candidate.is_absolute():
        candidate = root / candidate
    if not candidate.absolute().is_relative_to(root):
        return None
    current = root
    for part in candidate.absolute().relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ConfigCompatibilityError("workflow report input contains a symbolic link")
    path = candidate.resolve()
    return path if path.is_relative_to(root) else None


def _page(root, candidate, environment):
    path = _inside(root, _local_path(candidate, environment, "EXPORTS"))
    if path is None:
        return None
    if path.is_dir():
        path /= "index.html"
    elif path.suffix == ".json":
        path = path.parent / "index.html"
    return path if path.is_file() and path.suffix == ".html" else None


def _latest(root, namespace, environment):
    from ovlab_runner.canonical_readers import read_json
    latest = _inside(root, namespace / "latest.json")
    if latest is None or not latest.is_file():
        return None
    build = read_json(latest).get("build_id")
    if not isinstance(build, str) or _IDENTIFIER.fullmatch(build) is None:
        raise ConfigCompatibilityError("workflow report latest pointer has an unsafe build identity")
    return _page(root, namespace / build, environment)


def _output(document):
    if not isinstance(document, Mapping):
        return None
    return document.get("interactive_output") or document.get("output")


def _run_views(result, environment):
    from ovlab_runner.canonical_readers import open_evaluation_run, open_training_run
    views, seen = [], set()
    for records in result.get("nodes", {}).values():
        for category, record in records.items():
            if category not in {"train", "evaluate"} or not isinstance(record, Mapping):
                continue
            source = _local_path(record.get("run_path"), environment, "RUNS")
            if source is None and record.get("run_id") and environment.get("OVLAB_RUNS_ROOT"):
                from .run_references import resolve_run_reference_tree
                source = resolve_run_reference_tree(environment["OVLAB_RUNS_ROOT"], record["run_id"],
                    category=category, label="workflow canonical run").path
            if source is None or not source.is_dir():
                continue
            configured_root = environment.get("OVLAB_RUNS_ROOT")
            if configured_root:
                source = _inside(Path(configured_root).expanduser().resolve(), source)
                if source is None:
                    raise ConfigCompatibilityError("workflow canonical run is outside the configured runs root")
            # Staged training/checkpoint evidence is not a canonical view yet.
            # Keep its workflow status/failure context without fabricating a
            # sealed training manifest or masking the checkpoint failure.
            if category == "train" and not (source / "manifest.json").is_file():
                continue
            view = open_training_run(source) if category == "train" else open_evaluation_run(source, allow_partial=True)
            key = (view.category, view.run_id)
            if key in seen:
                raise ConfigCompatibilityError("workflow records duplicate canonical run identities")
            seen.add(key)
            views.append(view)
    return tuple(views)


def workflow_context(plan, result, export_root, *, environment=None, views=()):
    """Snapshot only selected workflow artifacts; never search unrelated exports."""
    from ovlab_runner.canonical_readers import read_json, sha256
    from ovlab_runner.report_verification import BUNDLE_SCHEMA, verify_report_bundle
    environment = dict(os.environ if environment is None else environment)
    root = Path(export_root).resolve()
    artifact_root = root / "overview" / ".artifact"
    source_roots = {(view.category, view.run_id): view.root for view in views}
    inputs = []

    def document(directory, name):
        path = _inside(root, directory / name)
        if path is None or not path.is_file():
            return {}
        value = read_json(path)
        inputs.append({"path": path.relative_to(root).as_posix(), "sha256": sha256(path),
                       "size_bytes": path.stat().st_size})
        return value

    def href(page):
        if page is None:
            return None
        manifest = page.parent / "manifest.json"
        if manifest.is_file():
            value = document(page.parent, "manifest.json")
            if value.get("schema_version") == BUNDLE_SCHEMA:
                verify_report_bundle(page.parent, source_roots=source_roots)
        return quote(os.path.relpath(page, artifact_root), safe="/")

    locations = []
    for node in plan.get("nodes", []):
        node_path = node["path"]
        for category, record in result.get("nodes", {}).get(node_path, {}).items():
            if category not in {"train", "evaluate"} or not isinstance(record, Mapping):
                continue
            run_id = record.get("run_id")
            if not isinstance(run_id, str) or _IDENTIFIER.fullmatch(run_id) is None:
                raise ConfigCompatibilityError("workflow report contains an invalid run identity")
            base = root / category / node_path
            child = record.get("result", {})
            post = record.get("postprocessing", child.get("postprocessing", {}))
            html_result = post.get("report") or child.get("performance_report") or child.get("report") or child
            report = _page(root, _output(html_result), environment) or _latest(root, base / "html" / run_id, environment)
            if report is None:
                # Profile names in historical interactive bundles are recorded
                # path components, never current provider/default identifiers.
                candidates = [_latest(root, pointer.parent, environment)
                              for pointer in (base / "interactive" / run_id).glob("*/latest.json")]
                candidates = [page for page in candidates if page is not None]
                report = candidates[0] if len(candidates) == 1 else None
            isolated_result = record.get("isolated_export") or post.get("isolated_export") or child.get("isolated_export")
            isolated = (_page(root, _output(isolated_result), environment)
                        or _latest(root, base / "isolated" / run_id, environment)
                        or _page(root, base / "isolated" / run_id, environment))
            locations.append({"node": node_path, "category": category, "kind": "run", "run_id": run_id,
                              "report_href": href(report), "isolated_href": href(isolated)})
    for category, groups in result.get("grouped", {}).items():
        if category not in {"train", "evaluate"}:
            continue
        for node_path, record in groups.items():
            output = _page(root, _output(record.get("result", {})), environment)
            if output is None:
                continue
            metadata = document(output.parent, "metadata.json")
            summary = document(output.parent, "quick-comparison.json")
            comparison = document(output.parent, "comparison.json") if category == "train" else metadata.get("comparison", {})
            metadata_path = output.parent / "metadata.json"
            locations.append({"node": node_path, "category": category, "kind": "grouped",
                              "report_href": href(output),
                              "metadata_href": quote(os.path.relpath(metadata_path, artifact_root), safe="/") if metadata_path.is_file() else None,
                              "metadata": metadata, "summary": summary, "comparison": comparison})
    return {"workflow": {"plan": _plain(plan), "result": _plain(result), "locations": locations,
                         "artifact_inputs": sorted(inputs, key=lambda row: row["path"])}}


def render_workflow_overview(repository_root, environment, plan, result, export_root, *, reporting=None):
    """Worker entrypoint: render through the selected module and generic publisher."""
    from .application import OvlabApplication
    from .report_services import ReportService
    environment = dict(os.environ if environment is None else environment)
    root = Path(export_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    configured = dict(reporting if reporting is not None else plan.get("reporting", {}))
    reference = configured.get("config")
    if not isinstance(reference, str) or not reference:
        raise ConfigReferenceError("workflow reporting requires an explicit reporting.config")
    views = _run_views(result, environment)
    context = workflow_context(plan, result, root, environment=environment, views=views)
    # Keep publication results operational inside this worker; the response is
    # translated to the caller's display root only after filesystem use.
    display = environment.get("OVLAB_EXPORTS_DISPLAY_ROOT")
    local_environment = {**environment, "OVLAB_EXPORTS_DISPLAY_ROOT": environment.get("OVLAB_EXPORTS_ROOT", str(root))}
    service = ReportService(OvlabApplication(repository_root, environment=local_environment))
    published = service.publish_views(views, kind="overview", name=result["experiment_id"],
        config=reference, context=context, output_root=root, target_namespace="overview")
    target = Path(published["output"])
    relative = (target / "index.html").relative_to(root).as_posix()
    title = html.escape(str(plan.get("name", plan.get("id", "Workflow"))))
    href = html.escape(quote(relative, safe="/"), quote=True)
    pointer = root / f".index.{uuid.uuid4().hex}.tmp"
    try:
        pointer.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={href}"><title>{title}</title></head><body><a href="{href}">{title}</a></body></html>', encoding="utf-8")
        pointer.chmod(0o644)
        pointer.replace(root / "index.html")
    finally:
        pointer.unlink(missing_ok=True)
    _atomic_json(root / "experiment.json", result)
    if display and environment.get("OVLAB_EXPORTS_ROOT"):
        actual = Path(environment["OVLAB_EXPORTS_ROOT"]).expanduser().resolve()
        if target.is_relative_to(actual):
            published = {**published, "output": str(Path(display) / target.relative_to(actual))}
    return {**published, "overview": str(root / "index.html")}


def _invoke_overview_worker(repository_root, environment, plan_path, result_path, output, config, *, runner=None):
    command = [str(Path(repository_root) / "ovlab"), "report", "overview", "--plan", str(plan_path),
               "--result", str(result_path), "--output", str(output), "--config", config, "--json"]
    options = dict(cwd=repository_root, env=environment, stdout=subprocess.PIPE, text=True)
    if runner is not None:
        completed = runner(command, **options, check=False)
    else:
        # A detached supervisor receives SIGINT alone. Give the worker a chance
        # to stop its managed report container and release its mounts.
        with subprocess.Popen(command, **options, start_new_session=True) as process:
            try:
                stdout, _ = process.communicate()
            except KeyboardInterrupt:
                process.send_signal(signal.SIGINT)
                process.communicate()
                raise
            completed = subprocess.CompletedProcess(command, process.returncode, stdout)
    try:
        payload = json.loads(completed.stdout)
    except (ValueError, TypeError) as exc:
        raise ConfigCompatibilityError("workflow report worker returned invalid JSON") from exc
    if completed.returncode != 0 or payload.get("status") != "success":
        errors = payload.get("errors", [])
        message = "; ".join(str(item.get("message", item)) for item in errors if isinstance(item, dict))
        raise ConfigCompatibilityError(f"workflow overview publication failed: {message or completed.returncode}")
    return payload["result"]


def publish_workflow_overview(repository_root, environment, plan, result, export_root, *, runner=None):
    """Host entrypoint: snapshot current evidence and invoke the isolated worker."""
    environment = dict(os.environ if environment is None else environment)
    root = Path(export_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    configured = plan.get("reporting", {})
    reference = configured.get("config")
    if not isinstance(reference, str) or not reference:
        raise ConfigReferenceError("workflow reporting requires an explicit reporting.config")
    if not configured.get("enabled", True):
        _atomic_json(root / "experiment.json", result)
        return {"status": "disabled", "output": str(root), "canonical_run_modified": False}
    inputs = Path(tempfile.mkdtemp(prefix=".overview-input-", dir=root))
    inputs.chmod(0o2755)
    try:
        _atomic_json(inputs / "plan.json", plan)
        _atomic_json(inputs / "result.json", result)
        return _invoke_overview_worker(repository_root, environment, inputs / "plan.json", inputs / "result.json",
                                       root, reference, runner=runner)
    finally:
        shutil.rmtree(inputs)

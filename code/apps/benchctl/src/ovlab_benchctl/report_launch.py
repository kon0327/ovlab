"""Host preparation and isolated Docker launch for report commands.

Only the selected report closure is composed. Verification uses the neutral base;
metric recomputation follows the run's recorded execution image.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from .errors import ConfigCompatibilityError, ConfigReferenceError


def _option(arguments, name):
    result = None
    for index, value in enumerate(arguments):
        if value == name:
            if index + 1 == len(arguments) or arguments[index + 1].startswith("--"):
                raise ConfigReferenceError(f"{name} requires a value")
            result = arguments[index + 1]
        if value.startswith(name + "="):
            result = value.split("=", 1)[1]
    return result


def _reference(arguments):
    explicit = _option(arguments, "--run")
    if explicit:
        return explicit
    # RUN is the first positional argument for report publish/verify/recompute
    # and isolated exports. Group selectors require an explicit report config.
    takes_value = {"--config", "--task", "--report-enabled", "--build", "--category", "--episode"}
    skip = False
    for value in arguments[2:]:
        if skip:
            skip = False
        elif value in takes_value:
            skip = True
        elif not value.startswith("-"):
            return value
    return None


def _replace_option(arguments, name, value):
    for index, item in enumerate(arguments):
        if item == name:
            arguments[index + 1] = value
        if item.startswith(name + "="):
            arguments[index] = name + "=" + value


def _recorded_execution(repository_root, arguments, environment, runner):
    """Re-render the last selected locked report without its authoring project."""
    from .application import OvlabApplication
    from .report_execution import recorded_report_image, validate_report_execution
    from .report_services import ReportService, ConfigReportUnavailableError
    from .report_settings import ReportSelection
    from ovlab_runner.canonical_readers import read_json
    operation = arguments[:2]
    if operation not in (["report", "publish"], ["train", "report"], ["export", "isolated"]):
        return None
    reference = _reference(arguments)
    if reference is None:
        return None
    category = "train" if operation == ["train", "report"] or _option(arguments, "--category") == "train" else "evaluate"
    app = OvlabApplication(repository_root, environment=environment)
    run = app._training_run(reference) if category == "train" else app._benchmark_run(reference)
    export_only = (operation == ["export", "isolated"] or
                   operation == ["report", "publish"] and _option(arguments, "--report-enabled") == "false")
    preferred = ("isolated", "html") if export_only else ("html", "isolated")
    # Either publication can retain the complete locked execution. Historical
    # bundles remain verifiable but cannot supply that execution themselves.
    for kind in preferred:
        try:
            verified = ReportService(app).verify(category=category, kind=kind,
                name=run.run_id, run_path=run.path)
        except ConfigReportUnavailableError:
            continue
        if verified.get("schema_version") != "ovlab.report-bundle/v1":
            continue
        break
    else:
        return None
    manifest = read_json(Path(verified["output"]) / "manifest.json")
    selected = dict(manifest["identity_inputs"]["selection"])
    execution = selected.pop("execution", None)
    if execution is None:
        raise ConfigCompatibilityError("this report has no locked worker image; select --config to prepare a qualified report")
    selection = ReportSelection.from_document(selected)
    execution = validate_report_execution(execution)
    if selection.module_hash != execution["module_hash"]:
        raise ConfigCompatibilityError("recorded report selection differs from its execution image")
    recorded_report_image(execution, runner=runner)
    return selection, execution


def selected_launch_execution(repository_root, arguments, *, environment, runner):
    """Resolve host authoring input before entering the frozen worker."""
    from .application import OvlabApplication
    from .extensions import ExtensionCatalog
    from .module_execution import module_store_root
    from .report_execution import prepare_report_execution, validate_report_capabilities
    from .report_selection import resolve_report_selection
    from .report_services import recorded_report_config
    values = environment
    training = arguments[:2] == ["train", "report"] or _option(arguments, "--category") == "train"
    if arguments[:2] == ["report", "publish"]:
        kinds = ("isolated",) if _option(arguments, "--report-enabled") == "false" else ("html", "isolated")
    elif arguments[:2] == ["report", "overview"]:
        kinds = ("overview",)
    elif arguments[:2] == ["export", "grouped"]:
        kinds = ("grouped",)
    elif arguments[:2] == ["export", "isolated"]:
        kinds = ("isolated",)
    else:
        kinds = ("html",)
    required = {"output_kinds": kinds,
                "run_categories": () if kinds == ("overview",) else (("train",) if training else ("evaluate",))}
    if values.get("OVLAB_REPORT_SELECTION") or values.get("OVLAB_REPORT_EXECUTION"):
        from .report_runtime import selection_from_environment
        from .report_execution import recorded_report_image
        selected, execution = selection_from_environment(values)
        validate_report_capabilities(selected, **required)
        recorded_report_image(execution, runner=runner)
        return selected, execution
    reference = _option(arguments, "--config") or values.get("OVLAB_REPORT_CONFIG")
    if not reference:
        recorded = _recorded_execution(repository_root, arguments, values, runner)
        if recorded is not None:
            validate_report_capabilities(recorded[0], **required)
            return recorded
    if not reference and not training and arguments[:2] in (["report", "publish"], ["export", "isolated"]):
        run = _reference(arguments)
        if run:
            source = OvlabApplication(repository_root, environment=values)._benchmark_run(run)
            reference = recorded_report_config(source.path)
    if not reference:
        raise ConfigReferenceError("select a report module configuration with --config or OVLAB_REPORT_CONFIG")
    offline = values.get("OVLAB_OFFLINE", "false").lower() in {"1", "true", "yes"}
    catalog = ExtensionCatalog(repository_root, environment=values, offline=offline)
    selection = resolve_report_selection(reference, repository_root, catalog=catalog)
    validate_report_capabilities(selection, **required)
    execution = prepare_report_execution(repository_root, selection,
        reporting_image=values.get("OVLAB_REPORTING_IMAGE", "ovlab-reporting:local"),
        store_root=module_store_root(repository_root, environment=values, runs_root=values["OVLAB_RUNS_ROOT"]),
        offline=offline, runner=runner, catalog=catalog)
    return selection, execution


def _report_request(repository_root, arguments, *, environment=None, runner=subprocess.run):
    """Prepare a Docker argv; source and verification mounts remain read-only."""
    repository_root = Path(repository_root).resolve()
    values = dict(os.environ if environment is None else environment)
    args = list(arguments)
    if args[:3] == ["run", "train", "report"]:
        args.pop(0)
    training = args[:2] == ["train", "report"] or _option(args, "--category") == "train"
    verify = "--verify" in args or args[:2] in (["report", "verify"], ["export", "verify"])
    recompute = args[:2] == ["report", "recompute"]
    data = Path(values.get("OVLAB_DATA_ROOT", repository_root.parent / "ovlab-data")).expanduser().resolve()
    model = Path(values.get("OVLAB_MODEL_DATA_ROOT", data)).expanduser().resolve()
    runs = Path(values.get("OVLAB_RUNS_ROOT", model / "runs" if training else data / "runs")).expanduser().resolve()
    exports = Path(values.get("OVLAB_EXPORTS_ROOT", model / "exports" if training else data / "exports")).expanduser().resolve()
    legacy = model / "training-runs"
    values["OVLAB_RUNS_ROOT"] = str(runs)
    if not runs.is_dir() and not (training and legacy.is_dir()):
        raise ConfigReferenceError(f"canonical run source directory does not exist: {runs}")

    def execute(command, **kwargs):
        return runner(command, env=values, **kwargs)

    selected_environment = {}
    if recompute:
        from .module_execution import recorded_recompute_image
        reference = _reference(args)
        if reference is None:
            raise ConfigReferenceError("report recompute requires a canonical run")
        image = recorded_recompute_image(runs, reference, runner=execute)
    elif verify:
        from .module_execution import _inspect_image
        base = values.get("OVLAB_REPORTING_IMAGE", "ovlab-reporting:local")
        inspected = _inspect_image(base, execute, required=True)
        if inspected["labels"].get("io.github.ovlab.deployment.contract") != "canonical-readonly-reporting-v2":
            raise ConfigCompatibilityError(f"reporting verification image needs rebuilding: {base}")
        image = inspected["id"]
    else:
        selection, execution = selected_launch_execution(repository_root, args, environment=values, runner=execute)
        image = execution["report"]["image_id"]
        selected_environment = {
            "OVLAB_REPORT_SELECTION": json.dumps(selection.document(), sort_keys=True, separators=(",", ":")),
            "OVLAB_REPORT_EXECUTION": json.dumps(execution, sort_keys=True, separators=(",", ":")),
            "OVLAB_MODULE_ARTIFACT_ROOT": "/opt/ovlab/module-artifact",
        }
    from ovlab_execution_sdk import Artifact, LaunchRequest, RuntimeMount, RuntimeRequirements
    mounts, group_roots = [], []
    canonical_roots = [(runs, str(runs))]
    if training:
        canonical_roots.append((legacy, str(legacy)))
    for source, target in canonical_roots:
        if source.is_dir():
            mounts.append(RuntimeMount(str(source), target, True))
            group_roots.append(source)
    if not recompute:
        if verify:
            if not exports.is_dir():
                raise ConfigReferenceError(f"report export directory does not exist: {exports}")
        else:
            exports.mkdir(parents=True, exist_ok=True)
            if exports.stat().st_uid == os.getuid():
                exports.chmod(0o2770)
        mounts.append(RuntimeMount(str(exports), str(exports), verify))
        group_roots.append(exports)
    # Keep source and output geometry unchanged across the worker boundary.
    translations = [(runs, runs), (exports, exports), (legacy, legacy)]
    for flag in ("--plan", "--result", "--output"):
        source = _option(args, flag)
        if source is not None:
            path = Path(source).expanduser().resolve()
            boundaries = (exports,) if flag == "--output" else (runs, exports)
            if not any(path.is_relative_to(boundary) for boundary in boundaries):
                raise ConfigReferenceError(f"report {flag} must be inside the configured runs or exports root when using Docker")
            _replace_option(args, flag, str(path))
    translated = []
    for value in args:
        prefix, candidate = (value.split("=", 1) if value.startswith("--") and "=" in value else ("", value))
        if prefix:
            prefix += "="
        path = Path(candidate).expanduser()
        if path.is_absolute():
            for source, target in translations:
                if path == source or path.is_relative_to(source):
                    candidate = str(target / path.relative_to(source))
                    break
        translated.append(prefix + candidate)
    groups = {os.getgid(), *(path.stat().st_gid for path in group_roots)}
    container_environment = {
        "OVLAB_MODEL_DATA_ROOT": str(model), "OVLAB_RUNS_ROOT": str(runs),
        "OVLAB_EXPORTS_ROOT": str(exports), "OVLAB_EXPORTS_DISPLAY_ROOT": str(exports),
        "OVLAB_RUNS_DISPLAY_ROOT": str(runs),
        "OVLAB_DERIVED_DISPLAY_ROOT": str(exports / ("train" if training else "evaluate") / "derived"),
        "OVLAB_ARTIFACT_UMASK": "0007", "OVLAB_EXPERIMENT_ID": values.get("OVLAB_EXPERIMENT_ID", ""),
        "OVLAB_EXPERIMENT_NODE": values.get("OVLAB_EXPERIMENT_NODE", ""), **selected_environment,
    }
    import uuid
    return LaunchRequest('ovlab-report-'+uuid.uuid4().hex[:12],Artifact('oci',image),('ovlab',*translated),
        RuntimeRequirements(read_only_root=True,network_isolation=True,mounts=tuple(mounts)),container_environment,
        groups=tuple(sorted(groups)),scratch_memory_mb=256)


def report_request(repository_root, arguments, *, environment=None, runner=subprocess.run):
    from .execution_artifacts import artifact_scope
    with artifact_scope(environment):
        return _report_request(repository_root,arguments,environment=environment,runner=runner)


def report_command(repository_root, arguments, *, environment=None, runner=subprocess.run):
    """Compatibility projection for callers inspecting the default Docker argv."""
    from .execution_engines import DockerEngine
    return list(DockerEngine().compile(report_request(repository_root,arguments,environment=environment,runner=runner)).arguments)



def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    root = Path(arguments.pop(0))
    try:
        # Reject unsupported flags before source acquisition, builds or mkdir.
        from .cli import _parser
        _parser().parse_args(arguments)
        request = report_request(root, arguments)
        from .execution_jobs import run_job
        print("ovlab: reporting: starting isolated worker", file=sys.stderr)
        return run_job(request,environment=dict(os.environ)).returncode
    except (OSError, ValueError, RuntimeError) as exc:
        from .cli import _classify, _json_output
        code, category = _classify(exc)
        if "--json" in arguments:
            _json_output(" ".join(arguments[:2]), "error", None,
                         ({"code": category, "type": type(exc).__name__, "message": str(exc), "context": {}},))
        print(f"ovlab: reporting: {exc}", file=sys.stderr)
        return code


if __name__ == "__main__":
    raise SystemExit(main())

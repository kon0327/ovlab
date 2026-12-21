"""Human-readable command summaries, detailed documents and output selection."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
import textwrap

from .command_protocol import CommandResult, ExitCode, write_json


def write_human(value) -> None:
    if isinstance(value, str):
        if value:
            sys.stdout.write(value.rstrip() + "\n")
    else:
        sys.stdout.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


_MISSING = object()


def _nested(document, path: str):
    value = document
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _first(document, paths: tuple[str, ...]):
    for path in paths:
        value = _nested(document, path)
        if value is not _MISSING and value is not None:
            return value
    return _MISSING


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)) and all(not isinstance(item, (dict, list, tuple)) for item in value):
        return ", ".join(_scalar(item) for item in value) if value else "none"
    if isinstance(value, dict):
        for key in ("id", "checkpoint_id", "resource_id", "name", "repository"):
            candidate = value.get(key)
            if isinstance(candidate, (str, int, float)):
                return str(candidate)
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if value is None:
        return "none"
    return str(value)


def table(rows, columns: tuple[tuple[str, tuple[str, ...]], ...], *, empty: str) -> str:
    """Render labeled, terminal-width-aware rows without dropping values."""
    rows = list(rows)
    if not rows:
        return empty
    headers = [label for label, _ in columns]
    values = []
    for row in rows:
        if not isinstance(row, dict):
            row = {columns[0][1][0]: row}
        cells = []
        for _, alternatives in columns:
            value = _first(row, alternatives)
            cells.append("-" if value is _MISSING or value is None or value == [] else _scalar(value))
        values.append(cells)

    terminal_width = shutil.get_terminal_size(fallback=(120, 24)).columns
    widths = [max(len(headers[i]), *(max(map(len, cell.splitlines()), default=0)
                                    for cell in (row[i] for row in values)))
              for i in range(len(headers))]
    # Keep common identifiers and status words intact. If they cannot fit,
    # records are easier to scan than a table that splits every word.
    minimum = [max(len(label), min(40, max(
        (len(word) for row in values for word in row[i].split()), default=0)))
        for i, label in enumerate(headers)]
    if sum(minimum) + 2 * (len(headers) - 1) > terminal_width:
        blocks = []
        label_width = max(map(len, headers))
        cell_width = max(1, terminal_width - label_width - 2)
        for row in values:
            lines = []
            for label, cell in zip(headers, row):
                parts = []
                for part in cell.split("\n"):
                    parts.extend(textwrap.wrap(part, width=cell_width, break_long_words=True,
                                               break_on_hyphens=False) or [""])
                lines.append(f"{label:<{label_width}}  {parts[0]}")
                lines.extend(" " * (label_width + 2) + part for part in parts[1:])
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
    while sum(widths) + 2 * (len(headers) - 1) > terminal_width:
        candidates = [i for i in range(len(widths)) if widths[i] > minimum[i]]
        if not candidates:
            break
        index = max(candidates, key=lambda i: widths[i] - minimum[i])
        widths[index] -= 1

    def line(cells):
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    lines = [line(headers), line(["-" * width for width in widths])]
    for row in values:
        wrapped = []
        for cell, width in zip(row, widths):
            parts = []
            for part in cell.split("\n"):
                parts.extend(textwrap.wrap(part, width=width, break_long_words=True,
                                           break_on_hyphens=False) or [""])
            wrapped.append(parts)
        for index in range(max(map(len, wrapped))):
            lines.append(line([cell[index] if index < len(cell) else "" for cell in wrapped]))
    return "\n".join(lines)


def _training_check_rows(document: dict) -> list[tuple[str, str]]:
    """Explain run health without treating a short validation as rollout proof."""
    result = document.get("result")
    if not isinstance(result, dict):
        return []
    if result.get("status") != "completed" or not result.get("checkpoint_id"):
        return [("check", "[CHECK] training or checkpoint finalization is incomplete")]
    steps = result.get("optimizer_steps")
    summary = "[OK] checkpoint finalized"
    if isinstance(steps, int):
        summary += f"; {steps} optimizer steps"
    if "adapter_parameter_count" in result:
        changed = result.get("changed_adapter_tensor_count")
        if isinstance(changed, int) and changed > 0 and result.get("identity_logit_max_absolute_error") == 0 and result.get("reload_logit_max_absolute_error") == 0:
            summary += f"; {changed} adapter tensors updated; exact save/reload"
        else:
            summary = "[CHECK] adapter update or save/reload evidence is incomplete"
    rows = [("check", summary)]
    validation = result.get("adapter_validation")
    if isinstance(validation, dict):
        accuracy, tokens = validation.get("action_token_accuracy"), validation.get("action_tokens")
        if isinstance(accuracy, (int, float)) and isinstance(tokens, int) and tokens > 0:
            prefix = "[CHECK]" if accuracy == 0 else "[INFO]"
            detail = f"{prefix} {accuracy:.1%} on {tokens} action tokens"
            entropy = validation.get("action_token_cross_entropy")
            if isinstance(entropy, (int, float)):
                detail += f"; CE={entropy:.3f}"
            detail += "; teacher-forced, rollout not measured"
            rows.append(("validation", detail))
    return rows


SUMMARY_FIELDS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "editor": (("status", ("status",)), ("editor", ("editor",)), ("opener", ("opener",))),
    "config validate": (
        ("valid", ("valid",)), ("kind", ("kind",)), ("mode", ("mode",)),
        ("experiment", ("experiment_id",)),
        ("scientific hash", ("scientific_config_hash",)),
        ("execution hash", ("execution_config_hash",)),
    ),
    "plugin check": (("plugin", ("id",)), ("valid", ("valid",)), ("checks", ("checks",)), ("runtime tested", ("runtime_tested",))),
    "deploy serve": (("socket", ("socket",)), ("closed", ("closed",))),
    "_worker health": (
        ("state", ("state",)), ("ready", ("ready",)),
        ("protocol", ("protocol_version",)), ("predictions", ("prediction_count",)),
    ),
    "deploy connect": (
        ("compatible", ("compatible",)), ("protocol", ("protocol_version",)),
        ("policy", ("policy",)), ("action horizon", ("minimum_action_horizon",)),
        ("compatibility issues", ("compatibility_issues",)),
        ("scientific hash", ("scientific_config_hash",)),
        ("execution hash", ("execution_config_hash",)),
    ),
    "deploy run": (
        ("deployment", ("deployment_id",)), ("status", ("status",)),
        ("image", ("image",)), ("host", ("host",)), ("port", ("port",)),
        ("quantization", ("quantization",)), ("side effects", ("side_effects_performed",)),
    ),
    "deploy inspect": (("deployment", ("deployment_id",)), ("state", ("state",)), ("ports", ("ports",))),
    "deploy verify": (("deployment", ("deployment_id",)), ("verified", ("verified",))),
    "deploy stop": (("deployment", ("deployment_id",)), ("status", ("status",))),
    "eval inspect": (("run", ("run_id",)), ("status", ("status",))),
    "eval verify": (("integrity", ("integrity",)), ("run", ("run_id",))),
    "eval compare": (("reference", ("reference_run_id",)), ("variant", ("variant_run_id",)),
                     ("pairs", ("pair_count",)), ("success rate delta", ("delta_success_rate",)),
                     ("bootstrap interval", ("bootstrap.delta_success_rate_interval",)),
                     ("McNemar p-value", ("mcnemar_exact_p_value",)),
                     ("discordant pairs", ("discordant_pairs",)),
                     ("precision pairs", ("sample_size.precision_pairs",)),
                     ("recommended pairs", ("sample_size.recommended_pairs",)),
                     ("planning limitation", ("sample_size.reason",)),
                     ("budgeted pairs", ("budget.pairs",)),
                     ("budget status", ("budget.status",)),
                     ("reference limitation", ("budget.reference.reason",)),
                     ("variant limitation", ("budget.variant.reason",)),
                     ("tasks exceeding reset supply", ("budget.reference.tasks_exceeding_available_initial_states",)),
                     ("estimated GPU hours", ("budget.estimated_gpu_hours",))),
    "eval run": (
        ("status", ("status",)), ("deployment", ("deployment",)),
        ("experiment", ("experiment",)), ("profile", ("profile",)),
        ("renderer", ("renderer",)), ("quantization", ("quantization",)),
        ("run", ("run_path",)),
        ("cleanup", ("cleanup",)), ("side effects", ("side_effects_performed",)),
    ),
    "run": (
        ("status", ("status",)), ("run", ("run_id",)), ("path", ("run_path",)),
        ("experiment", ("experiment_id",)), ("policy", ("policy",)),
        ("benchmark", ("benchmark",)), ("compatible", ("compatible",)),
        ("output", ("output_root",)), ("side effects", ("side_effects_performed",)),
        ("scientific hash", ("scientific_config_hash",)),
        ("execution hash", ("execution_config_hash",)),
    ),
    "run inspect": (
        ("run", ("run_id",)), ("status", ("status",)), ("policy", ("policy",)),
        ("benchmark", ("benchmark",)), ("tasks", ("task_count",)),
        ("rollouts", ("rollout_count",)), ("failure", ("failure_type",)),
    ),
    "run verify": (
        ("run", ("run_id",)), ("status", ("status",)), ("integrity", ("integrity",)),
        ("episodes", ("verified_episode_count",)), ("files", ("verified_file_count",)),
        ("failure", ("failure_type",)),
    ),
    "report recompute": (
        ("results agree", ("all_results_agree",)), ("episodes", ("episode_count",)),
        ("trace modified", ("original_trace_modified",)), ("metric API", ("metric_api",)),
    ),
    "report publish": (
        ("status", ("status",)), ("run", ("run_id",)),
        ("report", ("report.output",)), ("export", ("isolated_export.output",)),
        ("interactive", ("report.interactive_output",)),
        ("canonical run modified", ("canonical_run_modified",)),
    ),
    "report verify": (
        ("run", ("run_id", "name")), ("profile", ("profile_id",)),
        ("build", ("derived_build_id",)), ("status", ("status",)),
        ("integrity", ("integrity",)), ("files", ("verified_file_count",)),
        ("output", ("output",)),
        ("interactive", ("interactive_output",)), ("interactive integrity", ("interactive_integrity",)),
    ),
    "export isolated": (
        ("type", ("export_type",)), ("name", ("name",)),
        ("integrity", ("integrity",)), ("files", ("verified_file_count",)),
        ("runs", ("source_run_ids",)), ("output", ("output",)),
    ),
    "export grouped": (
        ("type", ("export_type",)), ("name", ("name",)),
        ("integrity", ("integrity",)), ("files", ("verified_file_count",)),
        ("runs", ("source_run_ids",)), ("output", ("output",)),
    ),
    "export generate": (
        ("type", ("export_type",)), ("name", ("name",)),
        ("integrity", ("integrity",)), ("files", ("verified_file_count",)),
        ("runs", ("source_run_ids",)), ("output", ("output",)),
    ),
    "export verify": (
        ("type", ("export_type",)), ("name", ("name",)),
        ("integrity", ("integrity",)), ("files", ("verified_file_count",)),
        ("runs", ("source_run_ids",)), ("output", ("output",)),
    ),
    "data archive": (
        ("status", ("status",)), ("targets", ("target_count",)),
        ("archive", ("archive_root",)), ("dry run", ("dry_run",)),
        ("forced", ("force",)),
    ),
    "data delete": (
        ("status", ("status",)), ("targets", ("target_count",)),
        ("dry run", ("dry_run",)), ("forced", ("force",)),
    ),
    "dataset resolve": (
        ("provider", ("provider",)), ("dataset", ("logical_name",)),
        ("revision", ("source_revision",)), ("resolution", ("resolution_id",)),
        ("format", ("preparation_format",)), ("state", ("state",)),
    ),
    "dataset fetch": (
        ("dataset", ("logical_name",)), ("version", ("dataset_version",)),
        ("id", ("dataset_id",)), ("state", ("state",)),
        ("path", ("host_path",)), ("reused", ("reused",)),
        ("samples", ("sample_count",)),
    ),
    "dataset import": (
        ("dataset", ("logical_name",)), ("version", ("dataset_version",)),
        ("id", ("dataset_id",)), ("state", ("state",)),
        ("path", ("host_path",)), ("reused", ("reused",)),
    ),
    "dataset prepare": (
        ("dataset", ("dataset_id",)), ("status", ("status",)),
        ("format", ("preparation_format",)), ("files", ("verified_file_count",)),
        ("path", ("host_path",)), ("reused", ("reused",)),
    ),
    "dataset inspect": (
        ("dataset", ("logical_name",)), ("version", ("dataset_version",)),
        ("id", ("dataset_id",)), ("provider", ("provider",)),
        ("state", ("state",)), ("format", ("preparation.format",)),
        ("path", ("host_path",)), ("revision", ("source_revision",)),
    ),
    "dataset verify": (
        ("dataset", ("dataset_id",)), ("status", ("status",)),
        ("files", ("verified_file_count",)), ("path", ("host_path",)),
    ),
    "train validate": (
        ("valid", ("valid",)), ("profile", ("profile_id",)),
        ("profile identity", ("normalized_profile_id",)), ("source", ("source",)),
        ("model initialized", ("model_initialized",)), ("network used", ("network_used",)),
    ),
    "train plan": (
        ("profile", ("profile_id",)), ("compatible", ("capabilities.compatible",)),
        ("mode", ("capabilities.training_mode",)),
        ("scientific plan", ("scientific_training_id",)),
        ("execution plan", ("execution_plan_id",)),
        ("estimated VRAM GiB", ("execution.estimated_vram_gib",)),
        ("network", ("execution.network",)),
    ),
    "train ablate validate": (
        ("valid", ("valid",)), ("suite", ("suite_id",)),
        ("variants", ("variant_count",)), ("ablation", ("ablation_id",)),
        ("model initialized", ("model_initialized",)), ("network used", ("network_used",)),
    ),
    "train ablate plan": (
        ("suite", ("suite_id",)), ("variants", ("variant_count",)),
        ("ablation", ("ablation_id",)),
        ("partition contract", ("scientific.partition_contract_id",)),
    ),
    "train ablate materialize": (
        ("suite", ("suite_id",)), ("variants", ("variant_count",)),
        ("ablation", ("ablation_id",)), ("output", ("output",)),
    ),
    "train ablate run": (
        ("suite", ("suite_id",)), ("status", ("status",)),
        ("ablation", ("ablation_id",)), ("shared split", ("shared_manifest_id",)),
        ("output", ("output",)),
    ),
    "train run": (
        ("status", ("status", "result.status")), ("run", ("run_id",)),
        ("checkpoint", ("checkpoint_id", "result.checkpoint_id", "checkpoint.checkpoint_id")),
        ("path", ("checkpoint_path", "host_path")), ("reused", ("reused",)),
    ),
    "train status": (
        ("run", ("run_id",)), ("status", ("status",)),
        ("checkpoint", ("checkpoint_id",)), ("failure", ("failure",)),
    ),
    "train inspect": (
        ("run", ("run_id",)), ("status", ("result.status",)),
        ("checkpoint", ("result.checkpoint_id",)), ("path", ("host_path",)),
        ("profile", ("plan.profile_id",)),
    ),
    "train verify": (
        ("run", ("run_id",)), ("status", ("status",)),
        ("files", ("verified_file_count",)),
    ),
    "train report": (
        ("training run", ("name", "training_run_id")), ("build", ("derived_build_id",)),
        ("integrity", ("integrity",)), ("output", ("output",)), ("reused", ("reused",)),
        ("provider", ("provider",)),
    ),
    "checkpoint export": (
        ("checkpoint", ("checkpoint_id",)), ("format", ("format",)),
        ("kind", ("kind",)), ("integrity", ("integrity",)), ("output", ("output",)),
    ),
    "checkpoint inspect": (
        ("checkpoint", ("checkpoint.checkpoint_id", "manifest.checkpoint_id")),
        ("kind", ("checkpoint.kind", "manifest.kind")),
        ("state", ("manifest.state",)), ("merge status", ("checkpoint.merge_status", "manifest.merge_status")),
        ("base checkpoint", ("checkpoint.base_checkpoint.resource_id", "manifest.base_checkpoint.resource_id")),
        ("path", ("host_path",)),
    ),
    "checkpoint verify": (
        ("checkpoint", ("checkpoint_id",)), ("status", ("status",)),
        ("files", ("verified_file_count",)), ("path", ("host_path",)),
    ),
}


def compact(command: str, result) -> str:
    if command == "playground stop":
        if not result["sessions"] and not result["models"]:
            return "No Playground sessions or managed models are running."
        models = ", ".join(result["models"]) or "none"
        return f"Playground sessions stopped: {result['sessions']}\nModels stopped: {models}"
    if command == "jobs list":
        return table(result, (("JOB", ("job_id",)), ("STATUS", ("status",)), ("EXPERIMENT", ("experiment_id", "id")),
                              ("EXIT", ("exit_code",))), empty="No detached workflows.")
    if command == "jobs logs":
        return "\n".join(result["lines"])
    if command in {"jobs status", "jobs cancel"}:
        row = result.get("job", result)
        lines = [f"job         {row['job_id']}", f"status      {row['status']}",
                 f"experiment  {row.get('experiment_id', row['id'])}"]
        if row.get("exit_code") is not None:
            lines.append(f"exit        {row['exit_code']}")
        if row.get("error"):
            lines.append(f"error       {row['error']}")
        for step in result.get("steps", []):
            details = step.get("run_id") or "pending"
            if "episodes" in step:
                details += f" · {step['episodes']} episodes"
            if step.get("loss"):
                details += f" · loss {step['loss'][-1]:.5g}"
            lines.append(f"{step['phase']:<12}{step['node'] or '<root>'}  {details}")
        if result.get("report"):
            lines.append(f"report      {row['exports_root']}/index.html")
        return "\n".join(lines)
    if command in {"run", "experiment plan", "experiment run"} and isinstance(result, dict):
        experiment_id = result.get("experiment_id")
        if result.get("source_type") == "run" and isinstance(result.get("id"), str) and result["id"]:
            from .run_references import run_hash
            lines = [f"run         {result['id']}", f"ID          {run_hash(result['id'])}"]
        else:
            lines = [f"experiment  {experiment_id or result.get('id', '-')}"]
            if isinstance(experiment_id, str):
                match = re.search(r"_([0-9a-fA-F]{8}|[0-9a-fA-F]{10})$", experiment_id)
                if match:
                    lines.append(f"ID          {match.group(1).lower()}")
        if "job_id" in result:
            lines.append(f"job         {result['job_id']}")
        if "target" in result:
            lines.append(f"target      {result['target']['id']}")
        if "status" in result:
            lines.append(f"status      {result['status']}")
        if "source_type" in result:
            lines.append(f"source      {result['source_type']}")
        if "verified_runs" in result:
            lines.append(f"verified    {len(result['verified_runs'])} runs")
        if "nodes" in result:
            lines.append(f"nodes       {len(result['nodes'])}")
        if "steps" in result:
            lines.append(f"phases      {len(result['steps'])}")
        if "selected_node" in result:
            lines.append(f"selection   {result['selected_node'] or '<root>'}")
        if isinstance(result.get("execution"), dict):
            execution = result["execution"]
            lines.append(f"execution   {execution.get('mode', '-')} (max {execution.get('max_workers', '-')} workers)")
        if rollouts := result.get("rollouts"):
            lines.append(f"rollouts    {rollouts['workers']} workers, {rollouts['block_size']} episodes per unit")
        if "pending_steps" in result:
            lines.append(f"resume      {len(result['pending_steps'])} pending phases")
        for key in ("overview", "runs_root", "exports_root"):
            if key in result:
                lines.append(f"{key:<11} {result[key]}")
        if isinstance(result.get("nodes"), list):
            rows = []
            for node in result["nodes"]:
                for phase in node.get("execute", []):
                    configuration = node.get("configuration", {}).get(phase, {})
                    rows.append({"node": node["path"] or "<root>", "phase": phase,
                                 "profile": configuration.get("profile", "-"),
                                 "checkpoint": ((configuration['checkpoint_from'] or '<root>') + ':train'
                                                if 'checkpoint_from' in configuration else '-')})
            if rows:
                columns = (("NODE", ("node",)), ("PHASE", ("phase",)), ("CONFIGURATION", ("profile",)))
                if any(row['checkpoint'] != '-' for row in rows):
                    columns += (("CHECKPOINT FROM", ("checkpoint",)),)
                lines.extend(("", table(rows, columns, empty="No executable phases.")))
        return "\n".join(lines)
    if command == "report auto" and isinstance(result, dict):
        lines = [f"source  {result.get('source_type', '-')}  {result.get('source', '-')}"]
        for item in result.get("exports", []):
            lines.append("")
            lines.append(f"{item.get('category', '-')}  {item.get('type', '-')} export")
            if item.get("node") is not None:
                lines.append(f"  node       {item['node'] or '<root>'}")
            lines.append(f"  runs       {', '.join(item.get('runs', []))}")
            lines.append(f"  output     {item.get('output', '-')}")
            if item.get("integrity") is not None:
                lines.append(f"  integrity  {item['integrity']}")
            if item.get("reused") is not None:
                lines.append(f"  reused     {_scalar(item['reused'])}")
        return "\n".join(lines)
    if command == "doctor":
        counts = result["counts"]
        lines = [
            "OVLAB doctor: " + ", ".join(f"{counts[key]} {key}" for key in ("ok", "warning", "error", "skipped"))
        ]
        for check in result["checks"]:
            lines.append(f"[{check['status'].upper()}] {check['name']}: {check['message']}")
            if check["remedy"]:
                lines.append(f"  Fix: {check['remedy']}")
        return "\n".join(lines)
    if command in {"plugin list", "module list"}:
        return table(result, (
            ("ID", ("id",)), ("KIND", ("kind",)), ("VERSION", ("version",)),
            ("SOURCE", ("source.kind",)), ("LOCATION", ("source.url", "source.path")),
            ("COMMIT", ("source.commit",)), ("VARIANTS", ("variants",)),
        ), empty="No plugin projects found.")
    if command in {"plugin inspect", "module inspect"}:
        lines = ["\n".join(f"{label}  {_scalar(result[label])}" for label in ("id", "kind", "version", "source", "capabilities"))]
        lines.append(table(result["variants"], (
            ("VARIANT", ("id",)), ("CONFIG TYPE", ("config_type",)), ("RUNTIME", ("runtime_status",)),
            ("PROFILES", ("supported_profiles", "supported_quic_profiles", "deployment.profile")),
            ("QUANTIZATION", ("deployment.quantization",)),
        ), empty="No policy variants found."))
        return "\n\n".join(lines)
    if command == "data list":
        rows = result.get("items", ()) if isinstance(result, dict) else ()
        return table(rows, (
            ("KIND", ("kind",)), ("ID", ("id",)), ("HASH", ("run_hash",)),
            ("STATE", ("state",)), ("TYPE", ("run_type",)), ("PATH", ("path",)),
        ), empty="No runs, reports, or exports found.")
    list_contracts = {
        "report profiles": ("profiles", (("ID", ("id",)), ("PROVIDER", ("provider",)),
                                         ("DESCRIPTION", ("description",))), "No report profiles found."),
        "dataset providers": ("providers", (("ID", ("id",)), ("VERSION", ("version",))),
                              "No dataset providers found."),
        "dataset list": ("datasets", (("DATASET", ("logical_name",)), ("VERSION", ("dataset_version",)),
                                      ("PATH", ("path",))), "No datasets found."),
        "train profiles": ("profiles", (("PROFILE", ("id",)), ("TEMPLATE", ("template",)), ("VALID", ("valid",)),
                                        ("PATH", ("path",))), "No training profiles found."),
        "checkpoint list": ("checkpoints", (("CHECKPOINT", ("checkpoint_id",)), ("KIND", ("kind",)),
                                            ("MERGE STATUS", ("merge_status",)), ("PATH", ("host_path",))),
                            "No checkpoints found."),
    }
    if command in list_contracts:
        if command == "checkpoint list" and isinstance(result, dict) and result.get("source") == "registry":
            return table(result.get("checkpoints", ()), (
                ("CHECKPOINT", ("checkpoint_id",)), ("REPOSITORY", ("repo_id",)),
                ("REVISION", ("revision",)), ("LOCAL", ("local_status",)),
                ("REMOTE", ("remote_status",)),
            ), empty="No registered checkpoints found.")
        key, columns, empty = list_contracts[command]
        rows = result.get(key, ()) if isinstance(result, dict) else ()
        return table(rows, columns, empty=empty)
    fields = SUMMARY_FIELDS.get(command)
    if fields is None or not isinstance(result, dict):
        return json.dumps(result, indent=2, sort_keys=True)
    rendered = []
    for label, paths in fields:
        value = _first(result, paths)
        if value is _MISSING:
            continue
        if label == "compatibility issues" and isinstance(value, list):
            value = len(value)
        rendered.append((label, _scalar(value)))
        if (command in {"eval run", "eval inspect", "eval verify", "run inspect", "run verify",
                        "report publish", "report verify", "train run", "train status",
                        "train inspect", "train verify"}
                and label == "run" and isinstance(value, str) and value):
            from .run_references import run_hash
            rendered.append(("ID", run_hash(Path(value).name)))
        elif (command == "train report" and label == "training run"
              and isinstance(result.get("training_run_id"), str) and result["training_run_id"]):
            from .run_references import run_hash
            rendered.append(("ID", run_hash(result["training_run_id"])))
    if command == "train run":
        rendered.extend(_training_check_rows(result))
    if not rendered:
        return json.dumps(result, indent=2, sort_keys=True)
    width = max(len(label) for label, _ in rendered)
    return "\n".join(f"{label:<{width}}  {value}" for label, value in rendered)


def write_result(command: str, response: CommandResult, *, detail: bool = False) -> int:
    """Render a successful command or the complete doctor diagnosis."""
    result = response.value
    failed = command == "doctor" and result["status"] == "error"
    if response.json_mode:
        errors = ()
        if failed:
            errors = tuple({
                "code": "diagnostic_failure", "type": "DiagnosticCheck",
                "message": check["message"],
                "context": {"check": check["name"], "remedy": check["remedy"]},
            } for check in result["checks"] if check["status"] == "error")
        write_json(command, "error" if failed else "success", result, errors)
    elif response.render == "raw" or detail:
        write_human(result)
    else:
        write_human(compact(command, result))
    return ExitCode.RUNTIME if failed else ExitCode.SUCCESS

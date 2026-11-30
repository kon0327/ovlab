"""Verified raw and grouped training exports inside an experiment tree."""

from __future__ import annotations

import csv

import html

import io

import json

from pathlib import Path

from ovlab_runner.errors import ArtifactError

from .isolated_index import render_isolated_index

from .comparison_index import build_training_comparison

from .training_derived import build_training_performance_model, _read_json, _read_metrics

SCHEMA = "ovlab.training-export/v1"

def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def _safe_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-" for char in value) or value in {".", ".."}:
        raise ArtifactError(f"{label} must be a portable identifier")
    return value

def _csv(rows: list[dict[str, object]]) -> bytes:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    return stream.getvalue().encode("utf-8")

def _chart(values: list[float], label: str) -> bytes:
    points = [(index, float(value)) for index, value in enumerate(values) if isinstance(value, int | float)]
    if not points:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 160" role="img" aria-label="{html.escape(label)}"><text x="20" y="80">No recorded values</text></svg>').encode()
    minimum = min(value for _, value in points)
    maximum = max(value for _, value in points)
    span = maximum - minimum or 1.0
    width = max(len(values) - 1, 1)
    line = " ".join(f"{20 + index * 600 / width:.1f},{140 - (value - minimum) * 120 / span:.1f}" for index, value in points)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 160" role="img" aria-label="{html.escape(label)}"><rect width="640" height="160" fill="#f7faff"/><polyline points="{line}" fill="none" stroke="#1557a2" stroke-width="3"/><text x="20" y="15" font-family="sans-serif" font-size="12">{html.escape(label)}</text></svg>').encode()


def training_record(source: Path, *, key_parameters=None):
    model = build_training_performance_model(source, key_parameters=key_parameters)
    plan = _read_json(source / 'training-plan.json')
    scientific = plan.get('scientific', {})
    profile = scientific.get('profile', {}) if isinstance(scientific, dict) else {}
    dataset = scientific.get('dataset', {}) if isinstance(scientific, dict) else {}
    profile_dataset = profile.get('dataset', {}) if isinstance(profile, dict) else {}
    dataset_id = dataset.get('dataset_id') if isinstance(dataset, dict) else None
    dataset_ref = profile_dataset.get('ref') if isinstance(profile_dataset, dict) else None
    tasks = profile_dataset.get('tasks') if isinstance(profile_dataset, dict) else None
    training_science = scientific.get('training', {}) if isinstance(scientific, dict) else {}
    objective = training_science.get('objective') if isinstance(training_science, dict) else None
    if objective is None:
        contract = scientific.get('trainer_contract', {}) if isinstance(scientific, dict) else {}
        objective = contract.get('objective') if isinstance(contract, dict) else None
    return {'source': source, 'model': model, 'dataset_id': dataset_id, 'dataset_ref': dataset_ref, 'task_ids': tasks if isinstance(tasks, list) else None, 'objective': objective}


def render_isolated(record, stage: Path):
    run_id = record['model']['training_run_id']
    source, model = (record['source'], record['model'])
    metrics = _read_metrics(source / 'metrics.jsonl')
    summary = {key: value for key, value in record.items() if key not in {'source', 'model'}}
    summary.update({'run_id': run_id, 'model': model})
    return render_files(stage, 'isolated', run_id, {'summary.json': _canonical(summary), 'metrics.jsonl': (source / 'metrics.jsonl').read_bytes(), 'metrics.csv': _csv(metrics), 'figures/training-loss.svg': _chart(model['series']['training_loss'], 'Training loss'), 'figures/vram-allocated.svg': _chart(model['series']['allocated_mib'], 'Allocated VRAM (MiB)')}, {run_id: model['source']['training_manifest_sha256']})


def render_grouped(records, stage: Path, *, group_name):
    rows = []
    for record in records:
        model = record['model']
        loss = model['series']['training_loss']
        rows.append({'run_id': model['training_run_id'], 'profile_id': model['profile_id'], 'dataset_id': record['dataset_id'], 'dataset_ref': record['dataset_ref'], 'task_ids': record['task_ids'], 'objective': record['objective'], 'optimizer_steps': model['system_metrics']['sample_count'], 'final_training_loss': loss[-1] if loss else None, 'peak_allocated_bytes': model['system_metrics']['peak_allocated_bytes'], 'estimated_total_gflops': model['system_metrics']['estimated_total_gflops']})
    dataset_ids = {row['dataset_id'] for row in rows}
    objectives = {row['objective'] for row in rows}
    task_sets = {None if row['task_ids'] is None else tuple(sorted(map(str, row['task_ids']))) for row in rows}
    task_compatible = task_sets == {None} or (len(task_sets) == 1 and None not in task_sets)
    comparable = len(dataset_ids) == 1 and None not in dataset_ids and (len(objectives) == 1) and (None not in objectives) and task_compatible
    comparison = {'status': 'comparable' if comparable else 'not_comparable', 'basis': 'same recorded dataset ID, task coverage and training objective' if comparable else 'dataset, task coverage or objective differs or was not recorded', 'dataset_coverage': rows, 'task_coverage': {row['run_id']: row['task_ids'] for row in rows}, 'paired_final_loss': {row['run_id']: row['final_training_loss'] for row in rows} if comparable else None}
    source = {record['model']['training_run_id']: record['model']['source']['training_manifest_sha256'] for record in records}
    return render_files(stage, 'grouped', group_name, {'run-summary.csv': _csv(rows), 'coverage.csv': _csv([{key: row.get(key) for key in ('run_id', 'dataset_id', 'dataset_ref', 'task_ids', 'objective')} for row in rows]), 'comparison.json': _canonical(comparison)}, source)


def render_files(stage: Path, kind: str, name: str, files, source):
    """Write presentation files; the generic publisher seals their inventory."""
    for relative, payload in files.items():
        path = stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    metadata = {"schema_version": SCHEMA, "export_type": kind, "name": name,
                "source_integrity": source}
    summary = build_training_comparison(_read_json(stage / "comparison.json")) if kind == "grouped" else None
    if summary:
        (stage / "quick-comparison.json").write_bytes(_canonical(summary))
    (stage / "index.html").write_text(
        render_isolated_index(stage, category="train", metadata=metadata, comparison_summary=summary), encoding="utf-8",
    )
    (stage / "metadata.json").write_bytes(_canonical(metadata))

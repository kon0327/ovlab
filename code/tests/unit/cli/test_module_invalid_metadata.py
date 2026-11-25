"""Malformed module controls retain configuration errors at the public CLI."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("directory,project,package,definition,invalid", (
    ("metric-example", "example-metric", "example_metric", "MetricDefinition",
     'MetricDefinition(metric_id="bad",method_version="1",display_name="Bad",'
     'description="Bad",scopes=("unsupported",),unit="step")'),
    ("report-example", "example-report", "example_report", "ReportDefinition",
     'ReportDefinition(report_id="bad",display_name="Bad",description="Bad",'
     'canonical_schemas=("fixture/v1",),run_categories=("unsupported",),profiles=())'),
))
@pytest.mark.parametrize("where", ("import", "describe", "wrong_definition_type"))
def test_module_invalid_metadata_is_configuration_failure(
        tmp_path, directory, project, package, definition, invalid, where):
    source = tmp_path / "independent-project"
    shutil.copytree(ROOT / "examples/module-extensions" / directory, source,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    control_path = source / f"src/{package}/plugin.py"
    original = control_path.read_text()
    if where == "import":
        sdk = "ovlab_metric_sdk" if directory == "metric-example" else "ovlab_report_sdk"
        control_path.write_text(f"from {sdk}.plugin import {definition}\ninvalid = {invalid}\n" + original)
    elif where == "describe":
        control_path.write_text(original.replace("    def describe(self):\n", f"    def describe(self):\n        return {invalid}\n"))
    else:
        control_path.write_text(original.replace("    def describe(self):\n", "    def describe(self):\n        return {'invalid': 'plain mapping'}\n"))
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"schema_version": "ovlab.extensions/v1", "projects": {
        project: {"source": {"kind": "local", "path": str(source)}}}}))
    result = subprocess.run([str(ROOT / "ovlab"), "module", "check", project,
                             "--registry", str(registry), "--json"],
                            env={**os.environ, "OVLAB_ROOT": str(tmp_path), "OVLAB_PYTHON": sys.executable,
                                 "PYTHONDONTWRITEBYTECODE": "1"},
                            text=True, capture_output=True)
    assert result.returncode == 3, result.stdout + result.stderr
    response = json.loads(result.stdout)
    assert response["status"] == "error" and response["result"] is None
    assert response["errors"][0]["code"] == "configuration_error"
    assert "invalid" in response["errors"][0]["message"] or "must describe" in response["errors"][0]["message"]

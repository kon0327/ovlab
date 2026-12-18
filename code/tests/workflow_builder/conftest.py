"""Small, offline source checkout for catalog tests, with no external providers."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def studio_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("build_catalog", ROOT / "deploy/scripts/build-workflow-catalog.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    root = tmp_path / "checkout"
    (root / "plugins").mkdir(parents=True)
    (root / "plugins/registry.json").write_text(json.dumps({"schema_version": "ovlab.extensions/v1", "projects": {}}))
    (root / "examples/experiments").mkdir(parents=True)
    (root / "experiments/workflows").mkdir(parents=True)
    (root / generator.EDITOR).mkdir(parents=True)
    for name in generator.ASSETS:
        shutil.copyfile(ROOT / generator.EDITOR / name, root / generator.EDITOR / name)
    for names in generator.COMPONENTS.values():
        for name in names:
            target = root / "config" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "config" / name, target)
    for name in generator.EXAMPLES:
        (root / "examples/experiments" / name).write_text(
            'schema_version: "ovlab.experiment/v1"\nkind: workflow\nid: public-example\nname: Public\n'
            'reporting:\n  config: module://reports-standard/report/workflow.yaml\n'
        )
    return root, generator

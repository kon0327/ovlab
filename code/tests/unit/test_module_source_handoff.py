"""Module resources follow their verified physical source across control loads."""
import os
from pathlib import Path
import subprocess
import sys

from ovlab_benchctl.config_bundle import _module_source_files


def test_selected_module_resources_survive_same_process_source_handoffs(tmp_path):
    script = r"""
import json,shutil,sys
from pathlib import Path
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_artifacts import freeze_module_artifact,artifact_catalog
from ovlab_benchctl.module_catalog import load_module
root=Path(sys.argv[1]); source=root/'host-project'
package=source/'src/assetproof_metric'; package.mkdir(parents=True)
(package/'__init__.py').write_text('')
(source/'assets').mkdir(); (source/'assets/value.txt').write_text('original asset')
(source/'pyproject.toml').write_text(chr(10).join(['[build-system]', 'requires=["setuptools>=68"]', 'build-backend="setuptools.build_meta"', '']))
code = '''
from pathlib import Path
from ovlab_metric_sdk.plugin import MetricModule,MetricDefinition
class Plugin(MetricModule):
    def describe(self):
        asset=Path(__file__).parents[2]/'assets/value.txt'
        return MetricDefinition('assetproof.count','1','Count',asset.read_text(),('episode',),'count')
    def normalize_config(self,document,path): return {}
    def create_runtime(self,config): raise NotImplementedError('control resource fixture')
plugin=Plugin()
'''
(package/'plugin.py').write_text(code)
manifest={'schema_version':'ovlab.extension/v1','id':'assetproof','category':'module','version':'1',
          'providers':{'count':{'kind':'metric','api_version':'1','entrypoint':'assetproof_metric.plugin:plugin'}},
          'configs':{'root':'configs','templates':{}}}
(source/'extension.json').write_text(json.dumps(manifest))
catalog=ExtensionCatalog(root,document={'schema_version':'ovlab.extensions/v1','projects':{
    'assetproof':{'source':{'kind':'local','path':str(source)}}}})
ref='module:metric:assetproof/count'
assert load_module(catalog,ref).describe().description=='original asset'
evaluation=freeze_module_artifact(catalog,[ref],root/'store',purpose='evaluation')
recompute=freeze_module_artifact(catalog,[ref],root/'store',purpose='recompute')
(source/'assets/value.txt').write_text('modified host asset')
selected=load_module(artifact_catalog(evaluation),ref)
assert selected.describe().description=='original asset'
assert Path(sys.modules['assetproof_metric.plugin'].__file__).is_relative_to(evaluation.path)
# The remembered code identity must support relocation after the former source
# disappears; keeping a cached module object is insufficient for resource reads.
shutil.rmtree(source); shutil.rmtree(evaluation.path)
selected=load_module(artifact_catalog(recompute),ref)
assert selected.describe().description=='original asset'
assert Path(sys.modules['assetproof_metric.plugin'].__file__).is_relative_to(recompute.path)
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)],
                            text=True, capture_output=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert result.returncode == 0, result.stdout + result.stderr


def test_control_bundle_includes_project_assets_and_excludes_generated_metadata(tmp_path):
    for relative in ("assets/template.json", "src/project/__init__.py", "README.md",
                     ".git/objects/internal", "src/project/__pycache__/cached.pyc",
                     "project.egg-info/PKG-INFO"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    assert {path.relative_to(tmp_path).as_posix() for path in _module_source_files(tmp_path)} == {
        "assets/template.json", "src/project/__init__.py", "README.md"}

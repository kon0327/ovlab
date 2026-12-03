"""Frozen service identity must not depend on benchmark placement."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
from ovlab_benchctl.config_bundle import ConfigBundle,ConfigBundleBuilder
from ovlab_benchctl.evaluation_execution import _with_policy_service
from ovlab_execution_sdk import ExecutionCompatibilityError


def test_policy_service_is_included_in_verified_bundle(tmp_path):
    (tmp_path/'configs').mkdir()
    document={'components':{'policy':'policy.yaml'},'resources':{'registry':'registry.yaml'}}
    original=ConfigBundle('experiment.yaml',None,(),'a'*64)
    bundle=_with_policy_service(original,document)
    assert bundle.sha256!=original.sha256
    assert len(bundle.files)==1 and bundle.files[0]['path']=='.ovlab-policy-service.yaml'
    with ConfigBundleBuilder(tmp_path).materialize(bundle) as root:
        text=(root/'.ovlab-policy-service.yaml').read_text()
        assert 'policy.yaml' in text and 'benchmark' not in text
        manifest=json.loads((root/'.ovlab-bundle.json').read_text())
        assert manifest['bundle_sha256']==bundle.sha256
    with pytest.raises(ExecutionCompatibilityError,match='already in the bundle'):
        _with_policy_service(bundle,document)

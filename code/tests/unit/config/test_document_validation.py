"""Host and SDK report identical input problems through their own APIs."""
import pytest

from ovlab_benchctl import schema
from ovlab_benchctl.errors import ConfigSchemaError
from ovlab_policy_sdk import validation
from ovlab_policy_sdk.plugin import PolicyPluginValidationError


@pytest.mark.parametrize("api,error", [(schema, ConfigSchemaError), (validation, PolicyPluginValidationError)])
def test_document_primitives(api, error):
    api.exact_type(1, (bool, int), "value")
    api.exact_type("one", (int, str), "value")
    api.exact_type(False, (bool, str), "value")
    with pytest.raises(error, match="value must be int/str, got bool"):
        api.exact_type(True, (int, str), "value")
    with pytest.raises(error, match="value must be bool"):
        api.exact_type(1, bool, "value")
    with pytest.raises(error, match="value must be a number"):
        api.number(True, "value")
    with pytest.raises(error, match="value must not be empty"):
        api.non_empty_string("  ", "value")
    with pytest.raises(error, match="value must be one of: x, y"):
        api.enum("z", ("x", "y"), "value")


@pytest.mark.parametrize("api,error", [(schema, ConfigSchemaError), (validation, PolicyPluginValidationError)])
def test_document_keys(api, error):
    obj = {"field": 1, "option": True}
    assert api.mapping(obj, "obj", required=iter(["field"]), optional=["option"]) is obj
    with pytest.raises(error, match="obj is missing required keys: a, z"):
        api.mapping({}, "obj", required=("z", "a"))
    with pytest.raises(error, match="obj contains unknown keys: field, option"):
        api.mapping(obj, "obj")
    with pytest.raises(error, match="obj must have string keys"):
        api.mapping({1: None, "1": None}, "obj")


def test_yaml_boundaries_share_serialization_and_translate_invalid_input(tmp_path):
    from ovlab_benchctl import strict_yaml as host
    from ovlab_benchctl.errors import StrictYamlError
    from ovlab_config import strict_yaml as core
    from ovlab_policy_sdk import strict_yaml as policy

    value = {"name": "váhy", "enabled": False, "numbers": [1, 2]}
    assert host.dumps(value) == core.dumps(value) == policy.dumps(value)
    for parser, error in ((host, StrictYamlError), (policy, PolicyPluginValidationError),
                          (core, core.StrictYamlError)):
        assert parser.loads(host.dumps(value)) == value
        with pytest.raises(error, match="duplicate key"):
            parser.loads("name: 1\nname: 2\n")
        with pytest.raises(error, match="cannot read"):
            parser.load(tmp_path / "missing.yaml")

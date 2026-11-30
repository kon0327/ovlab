"""Structured extension locks and JSON Schema metadata need exact string keys."""
import pytest

from ovlab_benchctl import StrictYamlError, dumps, loads


@pytest.mark.parametrize("key", (
    "module:metric:metrics-standard/task-success", "$schema", "$defs", "a:b:c",
    'a "quoted" key', "windows\\style\\key", "Příliš žluťoučký", "", "---data", "...data",
    "line\nbreak", "\"quoted:key\"", "unicode-\u2603", "https://example.invalid/schema",
))
def test_quoted_keys_round_trip_without_implicit_types_or_syntax(key):
    document = {"metadata": {key: {"value": 1, "enabled": True}}}
    assert loads(dumps(document)) == document


def test_qualified_lock_keys_and_schema_properties_round_trip_in_sequences():
    document = {"providers": {"module:metric:owner/name": {"api_version": "1"}},
                "schemas": [{"$schema": "https://json-schema.org/schema", "type": "object"},
                            {"a:b": "value with: colon"}]}
    assert loads(dumps(document)) == document
    assert loads('"a:b": 1\n') == {"a:b": 1}
    assert loads('"key\\\"with:quote": 2\n') == {'key"with:quote': 2}


@pytest.mark.parametrize("text", (
    'key: 1\n"key": 2\n',
    '"key": 1\nkey: 2\n',
    '"key": 1\n"\\u006bey": 2\n',
    'items:\n  - key: 1\n    "key": 2\n',
    'items:\n  - "key": 1\n    key: 2\n',
))
def test_quoted_and_plain_duplicate_keys_are_rejected_after_decoding(text):
    with pytest.raises(StrictYamlError, match="duplicate key"):
        loads(text)


@pytest.mark.parametrize("text", (
    '"unterminated: 1\n',
    '"bad\\q": 1\n',
    '"valid" trailing: 1\n',
    '&alias: 1\n',
    '!tag: 1\n',
    '<<: *alias\n',
    '[complex, key]: 1\n',
))
def test_key_expansion_keeps_unsupported_yaml_features_invalid(text):
    with pytest.raises(StrictYamlError):
        loads(text)


@pytest.mark.parametrize("key", (1, True, None, ("tuple",)))
def test_yaml_emitter_still_rejects_non_string_keys(key):
    with pytest.raises(TypeError, match="unsupported YAML key"):
        dumps({key: "value"})


def test_plain_key_and_scalar_behavior_is_unchanged():
    assert dumps({"plain_key": 1, "artifact/path.json": True}) == "plain_key: 1\nartifact/path.json: true\n"
    assert loads('"true": false\n1: 3\nnull: null\n') == {"true": False, "1": 3, "null": None}

"""Translate strict YAML failures into policy validation errors."""
from ovlab_config import strict_yaml as _yaml

from .plugin import PolicyPluginValidationError as StrictYamlError


def loads(text, *, source="<string>"):
    try:
        return _yaml.loads(text, source=source)
    except _yaml.StrictYamlError as exc:
        raise StrictYamlError(str(exc)) from exc


def load(path):
    try:
        return _yaml.load(path)
    except _yaml.StrictYamlError as exc:
        raise StrictYamlError(str(exc)) from exc


dumps = _yaml.dumps

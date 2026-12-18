"""Small strict validation helpers available to plugin authors."""
from ovlab_config.validation import DocumentValidation

from .plugin import PolicyPluginValidationError


_validate = DocumentValidation(PolicyPluginValidationError)
mapping = _validate.mapping
exact_type = _validate.exact_type
enum = _validate.enum
non_empty_string = _validate.non_empty_string
number = _validate.number

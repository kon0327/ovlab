# OVLAB configuration primitives

`ovlab_config.strict_yaml` parses the strict YAML subset used by OVLAB.
`ovlab_config.validation.DocumentValidation` checks document keys and scalar
types using the exception class supplied by the caller. Both modules use only
the Python standard library. Host and SDK boundaries translate parsing errors
into their own public exception types.

Provider selection, schema versions, inheritance, and artifact identities
belong to the consumers of these primitives.

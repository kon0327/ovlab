# Historical reference sources

[compound-peft.zip](compound-peft.zip) stores all 130 files from the original
extracted reference, including five packaging metadata files omitted by the
generic Git ignore rules. Its SHA-256 is
`dc66838376f8b18e25861247242a32f9460991072275dd21a1957c03465b07e4`.
This ZIP was built locally from the verified tree. The original user-supplied
tarball has a separate reported identity in the [intake record](compound-peft.provenance.yaml).
The historical paths in that record describe the original extraction.

The [intake tests](../code/tests/unit/policies/openvla_quic/test_source_intake.py)
check the [original manifest](compound-peft.manifest.sha256) before restoring
its files into a temporary directory. They verify the content, attribution
and limitations. Paper equivalence remains unverified. Keep these sources
out of the runtime import path.

Runtime sources are selected by the [plugin registry](../docs/POLICY_PLUGINS.md)
and materialized into ignored `external/`. Their Git URLs and immutable commits
are recorded in the registry and source manifests. The portable QuIC runtime
uses registered `openvla-quic` and `quic-peft-vla` projects.

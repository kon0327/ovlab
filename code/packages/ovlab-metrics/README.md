# OVLAB generic metric services

This package owns neutral metric descriptors/results, trace requirements,
provider-independent episode evaluation, deterministic configuration hashing,
selected implementation registration and safe aggregation. It contains no
standard scientific algorithms, default provider list or metric-ID config codec.

Applications select module providers through the common OVLAB extension catalog
and metric SDK. The maintained methods and their modular configuration live in
[`modules/metrics-standard`](../../../modules/metrics-standard/README.md), which
registers 13 methods and selects 11 in its explicit default metric set.
Additional projects use the same interface. Importing `ovlab_metrics` itself is
lazy and does not load NumPy or any provider package.
Runtime DTO access imports the corresponding generic numerical contracts.

`canonical_config` accepts a provider-owned dataclass or mapping containing finite
JSON-compatible values (including enums and immutable nested mappings).
`config_hash` computes its deterministic SHA-256 identity. Runtime implementations
return the canonical `MetricResult` type and retain explicit available,
unavailable, insufficient-data, not-applicable and error states.

There is no implicit metric registry. Construct `MetricRegistry` from selected
implementations and their declared dependencies. Provider factories own config
normalization/decoding and must match their lightweight control declarations:
scientific identity, exact method version, unit, scopes, taxonomy, trace fields,
minimum samples and signal dtype/shape/access/required status. Factory-decoded
configs must retain the recorded normalized JSON values.

Episode and task scheduling follows explicit scoped result dependencies with
exact method versions. Missing selection, incompatible scopes and cycles fail
validation. Episode providers may also declare generic task summaries; task
providers consume only their declared results. Run-scope canonical persistence
is not yet supported. Before persistence, output validation checks the canonical
result type, identity, scope, context, status, sample count and config hash;
non-available results require a reason.

Offline replay recomputes and compares the complete episode and task result sets
using the run's exact recorded module artifact and recompute image. The
orchestrator owns source/config/method locks and worker image verification; this
package never discovers a current provider as a replay fallback. Historical
unlocked runs remain eligible for canonical integrity verification, while exact
module replay is unavailable.

# OVLAB metric module SDK

`ovlab_metric_sdk.plugin` and the package initializer use only the Python standard
library. `MetricModule.api_version` is `"1"`; scientific method versions belong
to `MetricDefinition.method_version` and are independent of package releases.

A registered metric provider exposes a `MetricModule` instance or class:

1. `describe()` returns an immutable `MetricDefinition`, including semantic ID,
   unit, supported scopes, metric level, failure-indicator flag, requirements,
   dependencies and config schema metadata.
2. `normalize_config(document, path)` validates the provider's owned settings,
   applies defaults and returns finite JSON-compatible values. Core serializes
   and hashes that normalized value. Report profiles do not choose metrics.
3. `create_runtime(config)` lazily imports runtime dependencies and returns
   `MetricRuntime(plugin, config)`. The plugin implements the existing neutral
   `ovlab_metrics.plugin.EpisodeMetricPlugin` or `TaskMetricPlugin` interface,
   or the neutral SDK `RunMetricPlugin` aggregation interface; the second field
   is its decoded provider-owned configuration. Before execution, call
   `runtime.validate_definition(module.describe())` to reject a factory whose
   actual metric ID, method version, unit, scope, taxonomy or direction differs
   from the control declaration. It also verifies exact trace-field/minimum-sample
   requirements and signal dtype/shape/access/required status, so a runtime
   cannot silently impose stronger conditions than its static preflight header.

Install the optional `runtime` dependency group when using the bridge. Control
hooks must not fetch resources, start a process/native runtime, mutate the
environment or import model, simulator or plotting libraries. Static requirements
describe trace fields and signal dtype/shape/access; runtime/preflight compares
dtype equivalence with the canonical NumPy contract. Dependencies identify an
explicitly selected metric ID, exact method version and consumed result scope.
Core owns dependency resolution, duplicate rejection and lifecycle, not the module.
`RunMetricPlugin.aggregate(run_context, metric_results, config)` consumes only
declared dependency results and returns the existing canonical `MetricResult`.
Run-scope scheduling and canonical persistence require orchestrator support;
declaring a run metric alone does not activate that execution path.

Providers can also implement the optional `PairedSuccessModule` capability.
The `compare_paired_success` hook receives two inputs with a run ID, a shared
benchmark-plan ID, and authoritative boolean outcomes keyed by task and
rollout. Each outcome also records its seed and initial-state ID. The caller
supplies the independently verified complete pair roster. The hook returns a
JSON-compatible derived result with its scientific method identity and settings.

Paired providers may set `supports_noninferiority = True` to accept a
`noninferiority_margin` fraction in (0, 1). The provider owns the statistical
method. Return a `noninferiority` object containing the method identity,
margin, confidence level, interval and verdict. Leave the verdict null when
the data cannot support a decision.

Paired providers may set `supports_sample_size = True` to accept a nested
`sample_size` setting with `target_delta`, `power` and `alpha` fractions.
Return a `sample_size` object with status `estimated` and a positive integer
`recommended_pairs` for the whole follow-up, or `insufficient_data` with
a null count and reason. Providers own statistical assumptions and task
allocation. The caller projects GPU time from the two verified runs.

No standard metric implementation lives in this package. Canonical metric result
types remain owned by `ovlab_metrics`, including unavailable/insufficient/error
statuses. New module runtime activation and source freezing are orchestrator
responsibilities; merely registering metadata is not an execution qualification.

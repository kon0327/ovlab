# Standard scientific metric methods

`ovlab_metrics_standard` computes deterministic results from immutable episode
evidence. Callers supply traces or paired outcome records. The package uses
NumPy for numerical operations and leaves execution, I/O, and presentation to
their corresponding modules.

## Provider architecture and taxonomy

Episode plug-ins expose an immutable descriptor, inspectable requirements, a
typed default configuration, and a pure `evaluate(trace, config)` operation.
Task implementations aggregate homogeneous episode results. Each method has an
explicit provider in `extension.json`; the common catalog selects its control
entrypoint and the runtime factory imports only the implementation it needs.
The generic `MetricRegistry` contains only explicitly selected implementations.

Metric levels are exactly `TASK`, `ACTION`, and `SYSTEM`. Failure indicators
remain a cross-cutting `is_failure_indicator` property and are not a fourth
level.

| Metric ID | Level | Failure indicator | Scope | Required data | Unit |
|---|---|---:|---|---|---|
| `task.success` | task | no | episode/task | authoritative success signal, terminal status | boolean |
| `task.success_rate` | task | no | task | episode success results | ratio |
| `action.variance` | action | no | episode/task | executed actions and action spec | action unit² |
| `action.smoothness_1` | action | no | episode/task | ≥2 executed actions | action unit/control step |
| `action.smoothness_2` | action | no | episode/task | ≥3 executed actions | action unit/control step² |
| `failure.invalid_prediction_rate` | system | yes | episode/task | stored prediction validity | ratio |
| `failure.action_modification_rate` | action | yes | episode/task | requested and applied commands | ratio |
| `failure.repeated_no_op_rate` | action | yes | episode/task | contiguous executed commands | ratio |
| `failure.gripper_flicker_rate` | action | yes | episode/task | action spec and gripper commands | ratio |
| `failure.collision_rate` | action | yes | episode/task | semantic `safety.collision_event` | ratio |
| `system.inference_latency` | system | no | episode/task | prediction inference duration | ms |
| `episode.length` | system | no | episode/task | accepted executed actions; an empty trace has length zero | control step |
| `system.control_frequency` | system | no | episode/task | consistent declared action-interface frequency | Hz |

## Requirements and unavailable results

Requirements describe trace fields, canonical signals, shapes, dtypes, allowed
access classes, and minimum sample counts without running a metric. Expected
missing data becomes `UNAVAILABLE`; insufficient samples become
`INSUFFICIENT_DATA`; semantic irrelevance becomes `NOT_APPLICABLE`. None of
these states has a numeric value. Unexpected failures become concise `ERROR`
results in normal mode and are raised in strict mode.

`SignalValue.access` is retained in new traces so an offline metric can
explicitly consume evaluation-only or privileged evidence. Older traces with an
unknown access class remain usable but produce a requirement warning.

## Executed action sequence and formulas

Action metrics default to `APPLIED`, the exact command handed to the benchmark.
`REQUESTED` is selectable through typed configuration. Only `ExecutedAction`
entries participate: unselected action-chunk elements never affect a metric.
Sequences must have one consistent action specification, increasing contiguous
step indices, finite values, and a constant dimension.

For `T` commands with dimension `D`, population action variance is:

```text
Var_d = (1/T) Σ_t (a_t,d - mean_d)²
Var_a = (1/D) Σ_d Var_d
```

The discrete command-space smoothness metrics are:

```text
Smooth_1 = (1/(T-1)) Σ_t ||a_t - a_(t-1)||₂
Smooth_2 = (1/(T-2)) Σ_t ||a_t - 2a_(t-1) + a_(t-2)||₂
```

They are not physical velocity or acceleration and do not divide by elapsed
time. Dimensions are not implicitly normalized, so comparisons require the
same action specification.

## Success and task aggregation

The authoritative `benchmark.task_success` signal determines episode success;
terminal status is a consistency check. A contradiction produces `ERROR`.
Success-rate eligibility includes success, failure, time limit, policy error,
and—by configurable default—policy-attributable abort. Benchmark errors are
excluded. Because the current terminal contract cannot encode abort attribution,
the configuration decision is preserved in diagnostics rather than inferred.

Action metrics use macro aggregation: first one value per episode, then mean,
population standard deviation (`ddof=0`), median, minimum, and maximum. The
engine rejects mixed run/task IDs, versions, configuration hashes, action
sources, or action specifications and never silently drops `ERROR` results.

## Failure and system semantics

Repeated no-op thresholds, modification tolerances, and gripper flicker rules
are typed and hashed. Binary gripper deadbands are centered on their activation
threshold; signed conventions use positive/negative activation thresholds.
Collision rate consumes only the explicit semantic boolean
`safety.collision_event`. LIBERO currently does not provide it, so collision
rate is correctly unavailable rather than inferred from intended MuJoCo
contacts.

Inference latency uses only `ActionPrediction.inference_duration_ns`, converts
to milliseconds, and reports mean, median, linear-interpolated p95, extrema,
population standard deviation, and count. RPC round-trip and closed-loop step
latencies are distinct future metrics and are never estimated here.

Configurations have a canonical JSON representation and deterministic SHA-256
hash embedded in every registered metric result. This allows results to be
recomputed from immutable traces and prevents incompatible aggregation.

## Paired rollout success

`ovlab_metrics_standard.paired_success.compare_paired_success` takes two runs of
authoritative boolean `EpisodeOutcome` records. The caller verifies each
canonical run against its complete benchmark plan and supplies its run ID and
policy-independent benchmark plan ID. The plan identity covers the benchmark,
protocol, and intended pair roster. The caller supplies that roster as
`expected_pairs` and applies the same eligibility policy to both runs.

The comparison requires identical benchmark plan IDs and identical sets of
`(task_id, rollout_index)` keys matching the planned roster. Each key occurs once per run and its episode
seed and benchmark-defined initial state ID must match. A state ID may use an
index when the benchmark plan binds the exact initial-state collection. The
comparison treats an unmatched eligible outcome as an error.

The method reports `ΔSR = (variant-only − reference-only) / pair_count` and
the counts of all four paired outcomes. Rates pool episodes across tasks.
McNemar's two-sided exact test uses the binomial distribution with probability
`0.5` conditional on discordant pairs. Zero discordant pairs give `p = 1`.

The percentile interval resamples pairs with replacement within each task
while preserving task sizes. Drawing counts of negative, zero, and positive
changes from their task-specific multinomial distribution gives the same
bootstrap as drawing individual pairs. The recorded seed initializes PCG64,
strata run in lexicographic task order, and interval limits use linearly
interpolated quantiles. The interval holds the task set fixed. The complete
settings are included in the comparison result.

The `task-success` provider exposes the paired method through its optional
`PairedSuccessModule` hook. `ovlab eval compare` selects the provider explicitly
and records its source lock and both run-integrity digests. It invokes the
comparison in the current Python runtime and returns a derived result.

### Paired noninferiority

Set `noninferiority_margin` to a fraction strictly between zero and one
to add the paired Wald interval. Choose the largest acceptable decrease
in success rate before examining the results. A margin of 0.05 allows
five percentage points. The existing bootstrap and McNemar results remain
available alongside this comparison.

Let `n` count all verified pairs, `a` successes unique to the variant
and `b` successes unique to the reference. The paired differences are
−1, 0 or +1. The pooled difference is `d = (a − b) / n`. The two-sided
interval is `d ± z √((a + b − (a − b)² / n) / n²)`. This method uses
the conventional `z = 1.96` at 95% confidence for exact reproduction
of the archived analysis. Other confidence levels use the corresponding
standard normal quantile. The bounds are unrounded and unclipped.

The criterion is strict. The lower bound must exceed the negative margin.
`lower_bound_exceeds_negative_margin` records this numerical comparison
even for a point interval. When the observed differences have zero variance,
`status` is `insufficient_data` and `noninferior` is null. The normal
approximation assumes independent pairs and can be unreliable with few
discordances. Interpret the result only for the prespecified evaluation.

### Planning a follow-up from a paired pilot

Pass `sample_size={"target_delta": 0.05, "power": 0.8, "alpha": 0.05}` in
the provider settings to add a `sample_size` report. The three values must be
fractions strictly between zero and one. Power must exceed both 0.5 and alpha.
Omit the setting to leave the comparison unchanged.

Choose the absolute target difference `d = target_delta` before inspecting the
pilot effect. The pilot estimates `q = discordant_pairs / pair_count`. This
planning model assumes independent pairs, the same mixture of tasks, and a
stable aggregate discordance rate. It treats the pilot estimate as fixed.
Each pair consists of one episode per policy with matched reset evidence.

- `precision_pairs` estimates the number of pairs for a two-sided normal
  interval with confidence `1 − alpha` and half-width `d`. A paired difference
  is −1, 0 or +1. Its variance is at most its second moment `q`, so this
  criterion uses `n = z(1 − alpha/2)² q / d²`.
- `power_pairs` uses the [two-sided McNemar normal approximation, equation 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3842849/).
  With `z` denoting a standard normal quantile, it estimates
  `n = ((z(1 − alpha/2) √q + z(power) √(q − d²)) / d)²`.
  Even complete disagreement in one direction must permit rejection by
  the exact test, so this estimate has a lower bound of `ceil(1 − log2(alpha))`.
- Each estimate rounds up to whole blocks preserving the pilot task
  proportions. A pilot of 25 and 75 pairs per task has a four-pair block
  with one and three pairs respectively. `recommended_pairs` is the larger
  total for a fresh follow-up. `recommended_pairs_by_task` provides its
  allocation. The precision estimate also includes its own allocation.

For example, with `q = 0.32`, the settings above and ten equally weighted tasks,
the ±5 percentage point precision estimate rounds to 500 pairs. Detecting a
5 percentage point change at the requested power rounds to 1,010 pairs.
Each policy needs that many episodes. The planning alpha is separate from the
bootstrap confidence setting for the observed pilot.

When no discordances were observed, both estimates are null. When `0 < q < d`,
the proposed effect is impossible under the pilot discordance rate and only
the precision estimate is available. Both cases report `insufficient_data`
and a null recommendation. Collect more pilot evidence or reconsider the
design. Small pilots, few discordances, dependent resets, and heterogeneous
task effects can make the approximation unreliable. The exact test on the
completed study remains discrete, so its achieved power can differ from the
planning target.

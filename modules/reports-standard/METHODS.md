# Recorded-evidence presentation methods

The presentation methods below preserve the existing standard reporting
implementation. Moving ownership to this package does not change a scientific
metric method version. Recorded metric values, units, sample counts, statuses,
method versions and config hashes remain the authority; this module does not
recreate a metric implementation to fill a missing result.

## Recorded metrics and unavailable values

The specialized standard views support method `1.0.0` for the 13 standard
scientific metric IDs declared by the control contract. These requirements are
optional: a run is still reportable if a standard metric was not selected or
recorded. Generic metric tables preserve other metric IDs. A non-available
result is displayed with a null value and its recorded status/reason, never as
zero. Canonical task aggregates retain their recorded denominator, sample count,
excluded/unavailable counts and method/config/unit identity. An aggregate sample
standard deviation is unavailable for fewer than two eligible values.

## Trace-derived descriptive evidence

Action, timing and resource charts use the recorded trace or trainer telemetry.
They describe their source series and do not overwrite canonical scientific
results. Finite samples define `n`; non-finite sample counts remain separately
visible. The descriptive summaries retain minimum, 5th percentile, median,
arithmetic mean, sample standard deviation (`ddof=1` when `n >= 2`), 95th
percentile and maximum. Empty finite series produce null statistics. Quantiles
retain NumPy's existing default interpolation. Plot sampling is deterministic
and ordered; the complete recorded evidence remains available.

Inference latency converts canonical nanoseconds to milliseconds. RPC round
trip and closed-loop step durations use their separately recorded metadata.
They are distinct measurements. Applied/requested action series retain the
recorded action specification and units; comparisons do not infer physical
units for an incompatible action representation. End-effector positions are
shown only for the recorded supported proprioception sources and metre units.
VRAM bytes convert to MiB/GiB as labelled. Estimated compute retains its recorded
estimator method, formula and qualification rather than implying measured device
throughput.

## Outcomes and export summaries

Outcome presentation derives terminal-status counts from canonical episode
traces. One finalized episode is shown as a binary outcome; multiple finalized
episodes show a rate. The denominator includes finalized episodes and displays
missing episodes separately. Explicit failure, time limit and interrupted or
invalid execution remain distinct categories. This outcome view does not
replace the recorded `task.success` or `task.success_rate` result.

Export run summaries retain the proportion of successful episodes and a Wilson
95% interval using `z = 1.96`. With no episodes, the rate and interval are
unavailable. Action-metric summaries count available, unavailable,
insufficient-data and error results separately, preserve reasons and apply the
same descriptive summaries to finite available values. No missing result is
inserted into an aggregate as a zero.

## Grouped evaluation eligibility

Standalone grouped evaluation retains its strict benchmark-suite and recorded
metric compatibility checks. Experiment-scoped grouped presentation identifies
different benchmark suites, an empty shared-task set or incompatible metrics,
and withholds corresponding comparison figures/statistics. It retains each run's
complete tables and task coverage. Metric compatibility includes the recorded
method version, canonical config hash and unit on the selected task set.

Quick comparisons give each shared task equal weight. Variants are displayed
individually, rather than averaged into a model family. Numeric differences are
withheld between incompatible recorded metric identities or differing trial
seeds, initial-state identities or episode step budgets. Missing task values
remain unavailable. Success/invalid-prediction differences use percentage
points; other supported comparisons use percent change against the selected
reference. A zero reference has no relative percentage change. Action change
has no inferred preferred direction.

Inference and estimated compute per applied action retain the existing
amortization over recorded action counts before shared-task averaging. VRAM
comparisons use the maximum observed allocated value. Estimated-compute deltas
also require a compatible recorded estimator method. These values describe the
recorded executions; they do not establish controlled hardware rankings.

## Training eligibility

Training reports consume canonical trainer telemetry, not evaluation success
metrics. Loss, action-token accuracy, optimizer duration, memory and compute
series remain tied to their recorded objectives and evidence. Examples seen
include repeated training-stream records; dataset record counts remain a
separate quantity. Missing data-flow evidence produces unavailable input/output
samples rather than inferred examples.

Grouped training loss comparisons require the same recorded dataset ID,
compatible task coverage and recorded training objective. Missing identities or
different values prevent paired final-loss comparisons. Training and evaluation
are never combined into one metric ranking. Training performance differences
retain their descriptive interpretation and do not create an overall score.

## Rendering and provenance

HTML and JavaScript payloads preserve escaping, offline assets and explicit
canonical source references. The module returns only relative staged files.
Publication, safe-path enforcement, canonical integrity, durable source locks,
dependency/image identity, cache reuse and historical checksum verification are
core responsibilities. Historical output verification does not compare output
against a newly recomputed presentation model or current assets. Exact
rerendering requires the recorded source artifact and qualified environment;
it must not silently substitute a current renderer.

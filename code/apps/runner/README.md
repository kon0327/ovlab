# ovlab-runner

`ovlab-runner` is the synchronous, single-process orchestration layer connecting
one `BenchmarkAdapter`, one `PolicyAdapter`, immutable traces, offline metric
plug-ins, and an injected artifact store. It contains no concrete LIBERO or
OpenVLA dependency. External coordinators handle RPC, CLI composition, Docker,
parallel placement and retry. The runner also owns generic canonical readers and
report publication; concrete presentation belongs to independent report modules.

## Lifecycle and connection

The runner lifecycle is `CREATED → CONNECTED → RUNNING → COMPLETED|FAILED →
CLOSED`. `connect()` initializes both adapters, negotiates capabilities,
validates selected tasks, resolves metric IDs, checks recording-policy versus
signal requirements, and produces an immutable `ConnectionReport`. No rollout
starts after an incompatibility. `close()` is idempotent; `run()` releases both
adapters in `finally` while preserving its completed or failed state.

`ExperimentPlan` fixes the run context, ordered task IDs, rollout count, base
episode seed, maximum-step fallback, action execution policy, enabled and
required metrics, typed metric configurations, unavailable/error policies,
recording policy, artifact settings, and metadata. Its canonical JSON form and
SHA-256 hash are persisted. Episode seeds hash the base seed, stable task
identity/order, and rollout index without global random state.

## Rollout work units

`plan_rollout_units(plan, block_size=...)` partitions the full plan into ordered
task and rollout ranges. Each unit contains the original plan hash and task
position. `ExperimentRunner.run_unit(unit)` starts a fresh worker, validates the
unit against the full plan, performs the normal capability checks and executes
the selected episodes with the same IDs and seeds as `run()`. The method returns
the complete raw trace tuple and closes both adapters. A worker failure rejects
the whole unit. Coordinators can stage unit results independently of canonical
run publication. Call `run_unit()` directly from `CREATED` and create a fresh
runner for each unit.

For durable staging, give every worker a `FilesystemRolloutUnitStore` using the
same plan and `execution_sha256`. The caller derives this digest from verified
immutable execution inputs such as checkpoint, policy and benchmark versions.
Units also record the worker's observed identity and runtime. An adapter may
expose `rollout_identity()` with the stable scientific portion of that identity
when its runtime metadata contains worker-specific values. The default compares
the runtime metadata recorded immediately after connection.

`run_from_units(store, block_size=...)` requires the full set of verified units
from one runtime identity. It assembles their traces in plan order and runs the
usual metric and canonical publication stages. The filesystem store stages this
assembly so an interrupted attempt can be repeated against the same units.
Per-unit evidence preserves the worker provenance independently of the assembler.
After model loading, a provider can set `PolicyCapabilities.metadata["rollout_evidence"]`
using `ovlab_core.policy_evidence.policy_evidence(device=observed_device, gpu_model=observed_model)`.
The `ovlab.policy-evidence/v1` record requires an observed device. GPU model,
method identity, action head type and checkpoint identifiers are optional.
Omit the record if a single device cannot be established. A malformed record
fails connection preflight. The runner duplicates the record under each
unit's `policy_runtime` and verifies it against the stored capabilities on recovery.

Put timing and allocator counters in the separate `rollout_observations`
mapping. They stay in each unit's inventory. Offline assembly checks stable
model identity while allowing different worker placements and observations.
GPU estimates require CUDA evidence from every worker that executed episodes.
The assembler's hardware and configured resources cannot supply missing evidence.
Heterogeneous GPU models have no single model name in the aggregate.
The assembler checks the exact manifest SHA-256 from the initial inventory
again before consuming each block. A worker that dies before publishing a
block can leave a hidden temporary directory. Recovery uses only published
blocks and recomputes the entire unfinished range.

The CPU integration test at `code/tests/integration/test_rollout_recovery.py`
starts two processes, synchronizes their first inference and interrupts one
during trace publication. It compares all canonical task artifacts and the
verified pairing evidence against a serial execution of the same plan.

## Episode duration

The runner records `episode_duration_monotonic_ns` in trace metadata from
before the adapter resets through episode completion. Use
`ovlab_runner.canonical_readers.episode_duration_ns(trace["metadata"])`
for duration estimates. The reader also supports older traces with both
UTC episode timestamps and returns `None` if timing evidence is missing or
invalid. The outer trace bounds enclose events that can use simulator,
worker or UTC clocks. Their difference can span unrelated clock origins.

## Action chunks

- `RECEDING_HORIZON` predicts every step and executes index 0.
- `OPEN_LOOP_CHUNK` executes indices `0..H-1`, then replans.
- `FIXED_REPLAN_INTERVAL` executes at most the configured first `K` actions.

Prediction ID and selected chunk index are retained in every `ExecutedAction`.
No element beyond `H` is executed. Termination discards pending elements
immediately, and an instruction change invalidates a pending chunk. Step indices
start at zero. The task descriptor's declared maximum is authoritative; the
runner never adds an unrecorded boundary step.

## Recording and failures

One `EpisodeRecorder` owns one episode. It checks IDs, increasing unique step
indices, prediction/action relationships, one executed action per benchmark
step, monotonic final bounds, and single finalization. Predictions may remain
unexecuted and one prediction may supply several executed chunk actions.
Evaluation and privileged signals remain separate from `PolicyObservation`.

The recording policy explicitly controls observations, image arrays,
proprioception, raw policy output, evaluation signals, privileged signals, and
image stride. Mandatory lifecycle, prediction, and executed-action evidence is
always retained; omissions and the policy hash are written into trace metadata.

Policy failures finalize `POLICY_ERROR` without a fake action. Benchmark
failures finalize `BENCHMARK_ERROR`. Interruptions finalize `ABORTED` when safe
and are re-raised. `STOP_RUN` stops immediately, `CONTINUE_TASK` attempts the
next rollout of the same task, and `CONTINUE_RUN` skips its remaining rollouts
and proceeds to the next selected task.
The backward-compatible `BenchmarkAdapter.abort_episode()` hook releases active
benchmark resources so continuation is possible after a policy failure.

## Metrics and success

The raw trace is finalized and persisted before metrics run. Metric errors
cannot delete or rewrite it. Episode results are stored separately, then
homogeneous results are macro-aggregated per task. The benchmark provides
authoritative success, which the runner records independently of metric
selection. A selected metric may validate that evidence; the runner never
infers success from reward.

Inference duration comes from `ActionPrediction`. Runner call timing is
closed-loop telemetry stored on each executed action as start, finish, and
duration nanoseconds. Neither is labelled RPC latency.

## Artifacts

The filesystem store derives hashed safe keys rather than using IDs as paths:

```text
runs/evaluate/<run-key>/
├── manifest.started.json
├── source_config.yaml
├── resolved_config.yaml
├── plan.json
├── connection.json
├── tasks/<task-key>/episodes/<episode-key>/
│   ├── trace.json
│   ├── events.jsonl
│   ├── arrays/*.npy
│   ├── trace.finalized.json
│   ├── finalized.json
│   ├── metadata.json
│   └── metrics.episode.json
├── tasks/<task-key>/metrics.task.json
└── manifest.completed.json | manifest.failed.json
```

Structured fields use deterministic JSON, ordered event references use JSONL,
and numerical arrays use non-pickle `.npy` files with relative references,
dtype/shape declarations, and SHA-256 checksums. Reads reject missing, modified,
or path-traversing arrays. Writes use temporary sibling files and atomic rename;
started manifests, traces, results, and final manifests are never overwritten.
Partial directories remain distinguishable and no cleanup is automatic.

`metadata.json` is a compact, human-readable episode index generated after
episode metrics. It summarizes experiment and benchmark identity, scenario and
available environment details, the authoritative mission, model configuration,
checkpoint identity, UTC timestamps, terminal result, IDs, seeds, hashes, and
relative artifact links. It is deliberately derived from the immutable trace,
plan, started manifest, and metric results; those files remain the canonical
sources of truth. Unknown environment fields such as object inventories are
stored as unavailable rather than inferred.

`ExperimentRunner` accepts an optional immutable `RunConfigurationSnapshot`.
The filesystem and in-memory stores persist it before the plan and connection
report. Existing third-party `RunArtifactStore` implementations remain usable
without snapshots; stores must implement `write_configuration()` only when a
caller supplies one.

## Report module boundary

`canonical_readers` exposes verified evaluation/training views through
`ovlab-report-sdk`. `ReportPublisher` supplies bounded staging, validates complete
output inventories and unchanged canonical inputs, and atomically publishes
immutable builds and latest pointers. `report_verification` verifies new and
supported historical bundles without importing a renderer. Module source,
normalized config, assets, execution image and SDK context contribute to output
identity. Charts, tables, templates, HTML, scripts and styles live in the selected
module; the standard implementation is `modules/reports-standard`.

The optional real test uses pinned LIBERO plus a deterministic no-checkpoint
policy:

```bash
conda run -n openvla-oft env \
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  OVLAB_RUN_LIBERO_RUNNER=1 OVLAB_LOCAL_PROFILE=/path/to/local-profile.yaml \
  deploy/scripts/test.sh \
  code/tests/integration/runner/test_libero_runner_manual.py -q -s
```

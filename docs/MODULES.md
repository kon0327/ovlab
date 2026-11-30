# Developing metric and report modules

Metric and report projects use the same extension registry as model/benchmark
plugins. A module is an independent Python package with `extension.json`,
category `module`, and metric/report providers implementing the corresponding
SDK. Register a local directory or a Git URL with a full immutable commit.

Metric modules are active in production evaluation and offline replay. The
[standard module](../modules/metrics-standard/README.md) registers 13 methods;
`module://metrics-standard/metric-set/default.yaml` selects 11 explicitly. Generic
core owns selection, scheduling and canonical results; scientific methods and
their defaults belong to modules. The independent
[standard report project](../modules/reports-standard/README.md) owns presentation
for evaluation, training, comparisons and workflow overviews. Core owns immutable
publication and renderer-free integrity verification. The staged
contract and acceptance gates are in
[MODULE_ARCHITECTURE.md](MODULE_ARCHITECTURE.md).

## Independent examples

Start from the independently wheelable
[metric example](../examples/module-extensions/metric-example/README.md) or
[report example](../examples/module-extensions/report-example/README.md).
SDK contracts and runtime boundaries are documented in
[ovlab-metric-sdk](../code/packages/ovlab-metric-sdk/README.md) and
[ovlab-report-sdk](../code/packages/ovlab-report-sdk/README.md).

The metric SDK describes scientific identity, exact method version, scopes,
units, trace/signal requirements and scoped result dependencies. Its factory
returns a runtime implementation and typed config; the worker validates that
implementation against its control declaration before execution, including
identity, taxonomy, scopes, trace/minimum-sample requirements and signal
dtype/shape/access/required status. Factory decoding must preserve normalized
settings. Core validates each output's canonical type, method, unit, scope,
run/task/episode context, status, sample count and config identity before
persistence. The report SDK declares canonical/result compatibility and profiles, consumes recorded
data and returns a relative output inventory in core-owned staging.

Control hooks and package initializers must remain dependency-light. Import
runtime algorithms or plotting libraries only inside the runtime factory/render
hook. A report does not import a metric implementation or select metrics on
behalf of the experiment.

## Register, inspect and check

```bash
./ovlab module register examples/module-extensions/metric-example \
  --registry configs/extensions/module-example.json
./ovlab module register examples/module-extensions/report-example \
  --registry configs/extensions/module-example.json
./ovlab module list --registry configs/extensions/module-example.json
./ovlab module inspect example-metric --registry configs/extensions/module-example.json
./ovlab module check example-metric --registry configs/extensions/module-example.json
./ovlab module check example-report --registry configs/extensions/module-example.json
```

Registration can instead use `module register URL --commit FULL_COMMIT`.
`check` loads the selected SDK control implementation and semantically validates
declared templates, including inheritance. It does not initialize the numerical
runtime or render a report; output states `runtime_tested: false`.

Single-provider configuration has a small neutral envelope:

```yaml
schema_version: "0.1.0"
kind: metric
provider: module:metric:example-metric/trace-length
settings:
  multiplier: 1.0
```

Report configurations use `kind: report`, their report provider and an explicit
declared `profile`. The provider owns the schema and semantic normalization of
`settings`. A local file, for example `configs/metrics/my-length.yaml`, can be:

```yaml
extends: module://example-metric/default.yaml
settings:
  multiplier: 2.0
```

Relative inheritance stays inside its configuration owner. Crossing owners uses
an explicit `module://` reference. Child configs cannot change the inherited
provider or kind. All selected settings are normalized before freezing; invalid
values fail before runtime. Unselected unavailable projects are not acquired.

An experiment's `components.metrics` selects a `kind: metric_set` document.
Its `metrics` mapping names each selection with a user alias:

```yaml
schema_version: "0.1.0"
kind: metric_set
id: my-length-set
metrics:
  length:
    config: metrics/my-length.yaml
    enabled: true
    required: false
```

Each enabled config resolves to one qualified provider and scientific metric ID.
The resolver rejects duplicate scientific IDs. `required: true` requires
`enabled: true`; missing signals or unavailable results retain explicit statuses
and follow the protocol's unavailable-metric policy. User metric sets can also
`extends: module://metrics-standard/metric-set/default.yaml` and override existing
aliases, for example to select a custom metric config or disable an optional
method. Generic protocols, interfaces and artifacts continue to
use `ovlab://`; LIBERO benchmark and renderer defaults use `plugin://libero/`.

Selection records finite normalized JSON settings, exact method versions and
portable provider/source locks. Dependencies name explicitly selected scientific
IDs, exact method versions and consumed episode/task scopes. Missing selections,
incompatible scopes and cycles fail before execution. Episode methods may also
declare generic task summaries; task methods consume only declared results.
Run-scope result persistence requires a future canonical storage contract and is
rejected by production selection.

## Freeze and build

Use durable artifact storage outside the checkout. The commands below are
examples; choose the workspace path appropriate to the machine.

```bash
./ovlab module freeze --config configs/metrics/my-length.yaml \
  --purpose evaluation --store ../ovlab-data/modules \
  --registry configs/extensions/module-example.json --json
./ovlab module freeze --config module://example-report/default.yaml \
  --purpose report --store ../ovlab-data/modules \
  --registry configs/extensions/module-example.json --json
./ovlab module verify ../ovlab-data/modules/module-ARTIFACT_HASH --json
```

`--provider QUALIFIED_REF` can be repeated instead of supplying configs; it
freezes code without implying normalized runtime settings. Configs and providers
can be combined. `evaluation` and `recompute` accept only metric providers;
`report` accepts report providers. `--acquire` explicitly obtains selected pinned
sources when absent. Acquisition is never a frozen worker operation.

Artifacts retain selected source bytes, manifests, normalized configs, portable
locks and a complete inventory. They are content addressed, deduplicated and
verified before reuse. They survive removal of the original project/registry.
The execution image separately records its base, installed wheel hashes and
dependency environment. Retain both artifact and exact qualified image for
offline execution; a source artifact alone is not a dependency environment.

Build the role base with the current OVLAB packages/SDKs first, then compose:

```bash
bash deploy/scripts/build-images.sh reporting
./ovlab module build ../ovlab-data/modules/module-ARTIFACT_HASH \
  --base-image ovlab-reporting:local --image my-metric-worker:local \
  --offline --json
```

The same composer supports evaluation, recomputation and reporting role bases.
It freezes the selected local base identity, builds wheels in that image's
Python environment, installs at build time and restores its runtime user. It
retains verified control sources under `/opt/ovlab/module-artifact`; frozen code
must not recover from host checkouts, Git, installed project locators or network.

Production Docker runs prepare selected evaluation and recompute artifacts and
compose their worker images on the host before launch. The evaluation module is
attached to the benchmark worker; numerical module dependencies enter that
worker and the isolated replay image during image builds. They do not enter the
host control environment or the policy image. Workers never install packages.
The canonical plan retains selected configs, source/method locks and immutable
artifact, base-image and composed-image identities.

`./ovlab report recompute EVALUATION_RUN_ID` verifies canonical integrity and
recomputes the complete episode and task result sets in the exact recorded
recompute image. It validates the frozen source/config closure and image
provenance, then compares recorded outputs without modifying canonical data.
Missing recorded images or locks produce an explicit failure; replay never
substitutes a current module, mutable tag or host environment. Historical runs
without module execution locks still support canonical integrity verification,
but exact module replay is unavailable. Retain the recorded recompute image and
artifact alongside canonical runs.

Declare module Python dependencies in `pyproject.toml`. Additional dependencies
can use provider metadata `execution.requirements` pointing to a project-owned
lock such as `locks/runtime.requirements.txt`. The supported lock format is
`name==version --hash=sha256:DIGEST`, with optional line continuations/multiple
hashes. It forbids indirect includes, URLs, editable installs and index options.
Dependencies already supplied by the base cannot be replaced with other
versions. New dependency errors, distribution/import namespace or console-command
collisions fail the build. Existing base dependency diagnostics are recorded.
An offline build needs all dependencies available locally in its base.

The first qualified projects are pure Python. Building native extensions inside
the module's own import package is not yet qualified: the frozen loader loads
verified control sources, while external binary dependencies can be installed
in the role base. Extend that loader contract explicitly before claiming support
for a module whose runtime requires generated files inside its source package.

## Qualification expectations

Test control imports without numerical/native dependencies, invalid semantic
config, duplicate identities, exact API/method compatibility, missing required
signals/results, frozen source removal, and dependency conflicts. Metric tests
need fixed numerical expectations, units, denominators and unavailable statuses.
Reports must preserve canonical checksums, declare their files, invalidate cache
when assets change, and show incompatible/missing results explicitly.

## Select a production report module

An evaluation document explicitly selects its presentation:

```yaml
reporting:
  config: module://reports-standard/report/evaluation.yaml
  enabled: true
  on_task_finalize: true
  on_run_finalize: true
  failure_policy: warn
```

A workflow also selects a top-level `reporting.config` for its overview and
training/comparison jobs. Each evaluation can select its own report config.
`reporting.enabled: false` suppresses HTML while keeping isolated export; that
provider must declare `isolated`. Direct training uses `train run PROFILE
--report-config CONFIG`, separate from the hashed trainer profile.

```bash
./ovlab report publish RUN --config module://reports-standard/report/default.yaml
./ovlab train report RUN --config module://reports-standard/report/training.yaml
./ovlab export isolated RUN --config module://reports-standard/report/default.yaml
./ovlab export grouped comparison --runs RUN_A RUN_B --config configs/reports/local.yaml
./ovlab report verify RUN
./ovlab train report RUN --verify
```

Local report configs use `extends: module://reports-standard/report/default.yaml`
and override only owned `settings`. The host resolves/normalizes those settings
and freezes the selected project, assets and dependency lock. Report code is
composed over the reporting base, separately from evaluation/recompute closures;
no report source/config selection enters the scientific metric lock.

CLI browser jobs are `html`, `isolated`, `grouped`, and `overview`; a provider
explicitly declares the jobs and run categories it supports. Each such job must
return an `index.html` entrypoint and its complete relative output inventory.
Other SDK jobs, such as `json`, remain available for standalone module execution.
The core validates supported production jobs before expensive workloads start.

A report receives immutable canonical views and a finite JSON `context` snapshot.
Structural selectors use `context.selection.task_id`/`episode_id`; comparison
requests use `context.comparison.name`/`scope` (`experiment` or `standalone`).
These are request fields, not required keys in a provider's config schema.
Overview requests may have no completed runs yet, with the initial/running/failed
workflow recorded in context. A renderer must explain unsupported selectors
rather than silently producing a different scope.

The generic publisher checks the complete file inventory, canonical before/after
hashes, assets, normalized config, source/dependency/image identities and context.
It publishes immutable content-addressed builds and atomically advances
`latest.json`. Failed rendering preserves previous builds. Evaluation/training
HTML lives under `exports/.../html/RUN/BUILD`; isolated/grouped exports have their
own similarly versioned namespaces. The workflow's root `index.html` points to
its current overview. Canonical storage is mounted read-only; report mounts
retain host path geometry so relative links work with separate run/export roots.

`report publish RUN` without an explicit override reuses the selected execution
of an existing locked report, including its exact image. This allows re-rendering
after authoring sources/registry are removed. To change presentation, pass
`--config` explicitly. Missing exact images fail clearly. `report verify`,
`train report --verify` and `export verify` require neither the old renderer nor
current profile/assets. Historical formats use bounded readers and their stored
inventories; provenance is never invented for an unlocked historical report.

Qualification evidence and remaining gates are recorded in
[MODULE_ARCHITECTURE.md](MODULE_ARCHITECTURE.md).

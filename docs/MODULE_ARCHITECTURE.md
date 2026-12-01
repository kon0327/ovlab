# Metric and report modules: implementation plan

Status: **phases 1–4 implemented, reviewed and qualified below**.
Baseline:
`ce0e4d34ae991b584873d8d0f08d473cda457b9a`, 2026-11-25.
The preceding plugin migration and its qualification are recorded in
[EXTENSION_ARCHITECTURE.md](EXTENSION_ARCHITECTURE.md). Rebuilt-image CLI
qualification is recorded in [CLI_SMOKE_20261125.md](CLI_SMOKE_20261125.md).

## Architecture decisions

Keep metric and report modules separate. Metrics define scientific methods,
requirements and results. Reports consume those recorded results and canonical
traces through versioned interfaces. A report declares the result contracts it
can display; it does not select, install or recompute metrics implicitly.

The explicit experiment pipeline remains:

```text
model plugin -> benchmark plugin -> metric module(s) -> report module
```

This is a dependency and ownership graph, not a requirement for four containers.
Initially metrics continue to execute in the evaluation worker before the
canonical run is sealed. Reports execute separately with read-only canonical
inputs. Training telemetry stays owned by the trainer; the report interface
must support both training and evaluation from its first production activation.

Use the existing common catalog, registration, source acquisition, selected
locks and configuration discovery. Do not introduce a second module registry.
Ship two independent projects in the OVLAB repository:

```text
modules/metrics-standard/   # ovlab_metrics_standard Python distribution
modules/reports-standard/   # ovlab_reports_standard Python distribution
```

Both use `extension.json`, category `module`, project-owned `configs/`, package
metadata, dependency locks, documentation and assets. Register them beside the
plugins in the common registry. Additional projects support local directories
and full pinned Git commits through the same acquisition path. `external/` is
development/cache storage, not a runtime dependency. Moving existing plugins to
separate GitHub repositories is subsequent work.

Provider references retain all identity fields, for example
`module:metric:metrics-standard/task-success` and
`module:report:reports-standard/standard`. Configuration references use
`module://metrics-standard/...` and `module://reports-standard/...`.
The exact YAML keys are finalized with the phase 1 schema, rather than presenting
unimplemented syntax as a runnable example here.

## Audit of the current implementation

| Surface | Present coupling | Required change |
| --- | --- | --- |
| `extensions.py` | Catalog accepts metric/report metadata, but `validate_provider_api` rejects runtime module providers. | Dispatch by category/kind to a supported SDK contract; validate manifest and implementation against the SDK version. |
| `extension_compat.py` | Projects are projected into the legacy plugin build structure; modules are skipped. | Resolve module closures through the common catalog; keep any temporary compatibility facade out of the new authority. |
| `ovlab_metrics.registry.MetricRegistry.default` | Imports and constructs all 13 standard metrics. | Construct the registry from explicitly selected, locked providers. |
| `schema.py`, resolver `_metrics`, `ovlab_metrics.config` | Metric IDs determine accepted keys and concrete config classes. | Provider-owned config schema, semantic validation and canonical config codec. |
| `Runner._evaluate` / `_aggregate_task` | Special handling for `task.success_rate` and `task.success`. | Explicit result dependencies and generic scope-aware scheduling. |
| `artifacts/filesystem.py` episode metadata | Looks up a fixed `task.success` result. | Derive the recorded terminal outcome from the neutral trace contract; keep metric selection independent. |
| `offline_metrics.py` | Recreates current built-in implementations and config types. | Recreate the recorded metric provider, method version and config from its execution lock. |
| `derived.py`, `interactive.py`, `unified_reports.py`, `training_derived.py` | Fixed chart builders, default profile, templates and package asset roots. | Report SDK and project-owned renderers, profiles, presentation models and assets. |
| `exports.py`, `training_exports.py`, application/CLI dispatch | Publication infrastructure and concrete presentation are mixed. | Keep generic publication/integrity in core; route concrete tables, figures and pages through selected report providers. |

The current metric interfaces, requirements, result statuses, aggregation and
canonical formats are useful contracts. They do not yet constitute an external
module SDK: control imports currently pull NumPy/core runtime types, and metric
registration/config reconstruction still knows concrete implementations.

## Contracts and ownership

Add `ovlab-metric-sdk` and `ovlab-report-sdk` as neutral packages under
`code/packages/`. Each exposes a standard-library-only control module and a
separate runtime interface. Evolve/re-export existing neutral metric DTOs where
possible without duplicating their authority. After migration, `ovlab-metrics`
contains only generic evaluation/aggregation services; standard algorithms and
their config classes live in `ovlab_metrics_standard`.

The metric control contract describes semantic metric ID, method version,
scope, unit, optimization direction, required trace fields/signals and their
dtype/shape/access, config schema and dependencies on scoped metric results.
Runtime implements config decoding, episode computation and task/run aggregation
through neutral DTOs. The module owns normalization of its scientific config;
core owns deterministic serialization and hashing of that normalized value.
Control validation must not import Torch, native benchmarks or plotting stacks.

Separate these versions explicitly: extension manifest schema, provider API,
Python distribution, scientific method and canonical result schema. A package
release alone does not change a scientific method version. Reject conflicting
providers for the same semantic metric ID within one run, even if import order
would otherwise choose one. Dependencies resolve only within the experiment's
selected provider set, with an explicit locked closure. Reject unknown targets,
scope errors, cycles and conflicting config before GPU/native initialization.

The report control contract declares supported canonical schemas, run categories,
metric result IDs/method versions/units, profiles and asset inventory. Runtime
receives typed read-only canonical views and recorded metric results. It writes
relative output files to a core-owned staging directory and returns a bounded
inventory. It never imports a model/benchmark implementation or a concrete
metric implementation. Optional missing results remain visible with their
reason; required incompatibilities produce an actionable report error.

Core keeps canonical writers/readers, sealing, trace/video persistence, lifecycle,
resource limits, checksums, safe paths, locks, atomic publication and portable
export packaging. Modules own algorithms or presentation, including semantic
tables, statistical figures, HTML, CSS, JS and templates. Existing statistics
must move with their method definitions and retain comparison eligibility rules.
Rendering must not recalculate scientific results under a new method silently.

## Explicit configuration, identity and execution

Experiments select metric providers/configs and a report provider/profile
explicitly. A module includes modular defaults and one small authoring example
per supported category. User `extends`/overrides remain in ignored local config
directories and are resolved, validated and frozen before build/run. Reports
can be changed for an existing run without changing its scientific identity.

Use one catalog engine with three purpose-specific closures:

1. **Evaluation closure:** model, benchmark and selected metric providers,
   dependencies, normalized config and source identities. It participates in
   the scientific execution hash and canonical provenance.
2. **Recompute closure:** the exact recorded metric implementations, config,
   method versions and dependencies. It needs canonical traces, not model or
   native benchmark packages.
3. **Report closure:** selected report provider/profile, assets and renderer
   environment. It contributes to derived-output identity, not the scientific
   hash or policy/training image identity.

Persist portable locks and a durable content-addressed execution artifact for
metric/report code and dependency inventory. A commit string pointing to a
deleted temporary bundle is insufficient for offline replay. Store small code
artifacts once and reference them from runs; do not copy model weights into
them. Record the qualified worker image digest as well. Missing exact artifacts
fail explicitly; acquisition/build is a separate host operation. Frozen workers
do not run Git, pip, fetch or search unrelated installed projects/caches.

Add generic image composition to the build layer in phase 1: selected module
projects build wheels from locked sources, and a generated derived image installs
the selected wheel/dependency closure over the declared execution-role base.
Use this for the evaluation worker, a neutral recompute worker and reporting
worker. Module dependency locks must agree with the base environment; reject
conflicts during build rather than silently replacing benchmark dependencies.
No per-metric edit to the LIBERO Dockerfile, no copying every module directory,
and no report dependencies in policy/training images. Record the base digest,
selected closure and dependency lock in the derived image identity. Installation
and artifact acquisition happen at build time; runtime is network-independent.

A report build identity includes canonical input checksums, selected provider
source/lock, profile/config, all templates/scripts/styles/fonts, renderer API,
publisher contract and relevant runtime image/dependency identities. An asset
change invalidates the derived cache. Moving an unchanged local project does
not. Use the same bounded-path and selected-source rules as plugin bundles.

`reporting.enabled=false` continues to suppress HTML while preserving the
isolated export. Define the standard report provider's export-only capability
explicitly so disabling HTML does not accidentally omit required export assets.
Report failure leaves a completed canonical evaluation intact and produces a
failed postprocessing result/nonzero command status. Metric failure preserves
the existing required/optional metric and episode error policy.

## Implementation phases and commit gates

Each phase ends with a second review, fixes, relevant smoke, scoped cleanup and
a commit containing a usable pipeline. Do not activate half a production path.

### 1. SDKs, module loading and execution artifacts

- Add the two SDKs, category/kind-aware common loader, explicit module checks,
  provider config contracts, lock purposes and durable execution artifacts.
- Add generic selected-module image composition for evaluation, recompute and
  reporting roles. Keep the existing standard pipeline active in this phase.
- Retain verified control sources and frozen locations alongside installed
  wheels. The current loader verifies a selected physical entrypoint; wheel
  installation alone must not permit arbitrary installed-package fallback.
- Add independent CPU metric/report fixture projects with local and pinned-Git
  registration. Extend CLI discovery/inspect/check through the common extension
  backend, retaining distinct declarative/control/runtime check levels.
- Gate: clean installed SDKs, unrelated unavailable remote remains unused,
  unsupported/self-declared API rejected, selected artifact relocation,
  absent artifact fails closed, no host/Git/network fallback, dependency conflict
  rejection, public CLI registration/check/freeze/build/verify and isolated
  metric/report SDK execution in the composed CPU images. End-to-end production
  CLI module selection is activated and qualified in phases 2 and 3; phase 1
  must not add a temporary second evaluation/report command to claim that gate.

Commit boundary: infrastructure works for independent modules without changing
the existing production metric/report behavior.

### 2. Activate standard metric modules atomically

- Move all 13 standard implementations/configs into `metrics-standard`; select
  them explicitly in the remaining examples and defaults.
- Replace hardcoded schema/resolver/config reconstruction and default-registry
  imports. Replace success-rate branches with the generic dependency scheduler.
- Wire static dtype/shape/access checks, evaluation and offline recomputation
  to the same selected metric contracts and execution lock.
- Recompute dependencies and all recorded episode/task/run scopes. The current
  `offline_metrics.py` compares episode results only; its success flag is not
  evidence that task success-rate aggregation was replayed.
- Persist metric provider/method/config/source provenance before canonical seal.
  Preserve existing numerical methods, units, sample counts, denominators,
  status/reason handling, ordering and error policy.
- Gate: fixed-trace numerical oracles for all 13 metrics, dependency/cycle and
  duplicate tests, optional/required signal failures, offline replay with module
  source removed and network disabled, CLI CPU pipeline and real QuIC
  train -> checkpoint -> LIBERO eval -> report/export. Recompute must agree and
  all canonical hashes must remain unchanged.

Commit boundary: every new evaluation uses selected metric modules; current
reporting still consumes unchanged recorded results.

### 3. Activate independent report modules

- Move standard presentation code/assets/profiles into `reports-standard` and
  route application/report/export entrypoints through the report SDK.
- Cover evaluation, training, workflow overview, standalone and grouped reports,
  isolated/grouped exports and export-only mode in this phase. Preserve run
  comparability rules and clearly identify incompatible/missing metric methods.
- Retain generic publication and integrity machinery in core. Remove concrete
  default chart/template/profile dispatch from it.
- Split eager package initializers/readers so importing `ovlab_runner` or the
  neutral metric result API does not import standard metric implementations or
  concrete report engines. Keep SDK package initializers dependency-light too.
- Gate: report worker imports neither model/benchmark providers nor concrete
  metric implementations; render with those packages absent. Verify training
  and evaluation reports, grouped export integrity, browser/assets, escaped
  content, read-only canonical hashes, cache invalidation on asset/config change,
  report failure recovery and `reporting.enabled=false` isolated export.
- Repeat the CLI CPU and real QuIC workflow with the new reporting image; verify
  historical baseline reports/runs remain readable and verifiable.

Commit boundary: default metric/report packages are independently replaceable.

### 4. External author qualification and final cleanup

- Write developer guides for SDKs, manifest/config/lock layout, requirements,
  dependency declarations, builds, compatibility, recomputation and publication.
  Supply one runnable example per category plus modular defaults.
- Qualify a second external metric project and a separate report project through
  local and pinned-Git registration using only documented interfaces. Exercise
  a local config override selected explicitly by an experiment.
- Remove migration-only dispatch, ID branches and stale imports; update public
  CLI help, editor/config catalog and architecture documentation together.
- Gate: clean installation without repository-wide plugin/module `PYTHONPATH`,
  isolated source build with `external/` absent, frozen no-network execution,
  full affected regressions, CPU CLI, GPU matrix (Vanilla, merged LoRA 4bit,
  OFT, QuIC; QuIC also trains), final artifact integrity and scoped cleanup.

Commit boundary: a developer can add both module kinds without editing core or
LIBERO/model recipes. The documented commands reproduce that claim.

## Historical artifacts and scope limits

New configuration may break the development schema; retaining old authoring
aliases is not a design constraint. Existing canonical artifacts remain immutable
and verifiable. Historical results without a module lock must be identified as
such; do not fabricate provenance or substitute the newest installed metric.
A bounded legacy reader/recompute path may support known recorded built-in
method versions; unsupported exact replay must explain what is missing.

This work does not extract model/benchmark repositories, create a shared online
config marketplace, move checkpoints into Git/images, introduce new numerical
methods, or turn trainer telemetry into a new training-metric pipeline. Before
separate model repository publication, sibling support code must be packaged or
pinned explicitly rather than relying on `../_shared` paths.

## Plan audit and acceptance criteria

| Risk identified during review | Required guard |
| --- | --- |
| Registering metadata is mistaken for a usable runtime module. | Distinct check levels and actual independently packaged CLI fixtures in phase 1. |
| A second registry or legacy projection becomes authoritative. | One common catalog and selected lock engine; category-specific SDK adapters only. |
| Dependencies remain hidden in ID-specific core branches. | Explicit scoped dependency DAG and a custom metric proving no core edit is needed. |
| A dependency added for reports rebuilds model images or changes science hashes. | Separate closures/role composition and identity regression tests. |
| Offline replay records a commit but loses executable bytes. | Durable execution artifacts, exact environment identity, source-absent replay test. |
| Plugins must manually install every new module. | Generic build composition before production module activation. |
| Training/grouped/export-only behavior disappears during the report move. | Enumerated production coverage in phase 3, not deferred polish. |
| A report silently changes a scientific statistic or rewrites canonical data. | Recorded-result contracts, numerical oracles, read-only mounts and before/after hashes. |
| Missing metric data becomes zero, or different methods become comparable. | Preserve explicit statuses/reasons and version/unit/config-aware comparison. |
| Runtime searches caches, installed projects or the network. | Frozen selected closure tests with missing inputs and disabled network. |
| Updating built-ins makes historical verification depend on current algorithms. | Immutable readers, explicit historical provenance limitations, no implicit latest fallback. |

The implementation starts with the foundation qualified below. Production
activation must pass its own subsequent gates.

## Phase 1 implementation and qualification

The common loader now supports metric/report SDK API 1 independently of project
manifest and method versions. `module check` validates definitions and owned
templates without runtime factories; invalid import-time and returned SDK
metadata remain configuration errors. Wrong provider category/purpose is rejected
before acquisition. Config inheritance preserves the selected provider/kind and
semantically normalizes provider-owned settings.

`module freeze`, `module verify` and `module build` persist content-addressed
selected source/config artifacts and compose role images generically. Frozen
artifacts retain verified control source bytes alongside installed wheels. Build
checks module and dependency wheels before installation for distribution,
namespace and command collisions, rejects incompatible base pins, records exact
wheel/environment inventories, and installs only checked local wheels. Reused
base pins retain the base image's bytes. New dependency diagnostics fail; known
unrelated base diagnostics are recorded rather than hidden.

Real Docker qualification found that both a bare image ID and a locally recorded
repository digest can cause BuildKit registry resolution. The composer therefore
creates a private local alias of the captured image ID, verifies it around the
build, and removes only that owned alias. It never retags the selected user base.
Build logs go to stderr and `--json` stdout contains one JSON document.

Qualification used independent metric/report projects under
`examples/module-extensions/`. Both built through public `module build --offline`,
then ran with `--network none --read-only`, runtime UID 10001, after their original
project directories and registry were removed. The metric produced a deterministic
`example.trace_length@1.0.0` result from an existing canonical CPU trace. The report
rendered 30 recorded results without importing NumPy, model/benchmark code or
metric implementations. All **58 canonical files** retained identical hashes.
Both projects also passed public `module check` inside the frozen images.

A missing selected source was then rejected by both artifact verification and
frozen control loading despite an installed wheel being available. Independent
local and pinned-Git registration, wheel packaging and SDK runtime fixtures are
covered by 14 integration tests. The broad regression gate passed 667 tests;
seven socket tests denied by the sandbox passed on the permitted retry. The final
affected module/SDK/control gate passed **109 tests**, including 47 artifact/build
tests and six invalid-metadata cases through the real CLI. Numerical methods and
production pipeline defaults remain unchanged in this additive phase.

Local evidence is `/tmp/ovlab-module-phase1/`: build JSON/stderr, image identities,
frozen check output, runtime proof, retained source artifacts and negative-control
output. The developer entry point is [MODULES.md](MODULES.md). These checks qualify
the new foundation and isolated SDK execution; they do not claim that existing
production experiments already select module metrics/reports.


## Phase 2 implementation and qualification

All 13 standard methods and their configuration classes now live in the
independent `modules/metrics-standard` project, selected through the common
registry. The default set retains the previous 11 methods. Core owns generic
requirements, result validation and an explicit scope-aware dependency DAG; it
contains no success/success-rate dispatch or default concrete registry.
Scientific method bodies, units and defaults are unchanged. Run-scope execution
is explicitly rejected until its canonical persistence contract is available.

Evaluation freezes the selected methods/configuration/source closure before
native initialization and composes it over the benchmark image. Offline
recomputation uses a separate, exact recorded neutral image and durable artifact;
it compares both episode and task results. Missing exact sources fail before
factory execution. Frozen source handoff preserves project resources and
executable bits, and identical relocated source namespaces are rebound without
purging SDK or standard-library modules.

The broad regression gate passed **1514 tests, with two optional browser skips**.
The final source-closure gate passed **47 tests**. QuIC qualification uses the
registered vendor commit rather than the older package installed on the host.

Real CLI qualification on 2026-11-26 rebuilt all ten production role images
through isolated remote source acquisition, then passed:

- Independent CPU model/benchmark plugin evaluation: three episodes and three
  task aggregates. Recompute agreed in both scopes; all **58 canonical files**
  retained their hashes. Report and isolated export integrity passed.
- QuIC training -> finalized checkpoint -> native LIBERO evaluation -> report
  and export. Training performed three optimizer steps; checkpoint verification
  passed. Recompute agreed for the episode and task; all **43 evaluation** and
  **28 training canonical files** retained their hashes. This tests pipeline
  behavior, not trained policy quality.
- Both recomputations succeeded with an intentionally invalid mutable
  `OVLAB_REPORTING_IMAGE` override, proving selection of the exact recorded
  recompute image rather than a current reporting tag.

The GPU workflow is
`plugin-pipeline-smoke_2026-11-26_18-52-33_cff83ff12b`; finalized checkpoint
`checkpoint-9cf00be2436b8982489f02b1cc65e831`. CPU and GPU evaluations used the
same metric module hash
`f9f1be9b90ccb50d1b15984c47dbfe6ac6f04df92bc26673ee4b77adc6334115`
and exact recompute image
`sha256:65119c4498b00c0a13eff60bcf95e5ee6b9fef9f380bf8ed2fee26ed9dc6a812`.
The evaluation and recompute artifacts are respectively
`module-ff8eee71f25cad07f98ef51bbb76f27a9cb85fc84b951d1407176c0e463ccb24`
and `module-9777998604035d1e024ca899f6ae1f8ef990de3a09ed91c55287c691b3202a5f`.

Local logs, image identities and structured CPU/GPU evidence are retained under
`/tmp/ovlab-phase2-qualification/`. Successful GPU canonical runs, checkpoint,
reports and exact execution artifacts are retained in the configured data root.
Temporary CPU authoring configs and CPU-only images were removed. Existing user
containers, external checkouts and local deployment settings were preserved.
Production reports in this phase still use the existing presentation engines;
independent report activation is the next commit gate.

## Phase 3 implementation and qualification

Standard presentation is now the independent `modules/reports-standard` project:
control declaration, normalized settings, numerical presentation methods, HTML,
CSS, JavaScript, templates, profiles and its pinned dependency lock. Core routes
all evaluation/training reports, isolated/grouped exports and workflow overviews
through the selected report SDK. It retains bounded canonical readers, atomic
publication, locks, complete inventories and renderer-free verification. The old
concrete presentation implementations and obsolete export service/CLI path were
removed from core rather than retained as parallel dispatch.

Evaluation and workflow examples now select `reporting.config` explicitly.
Training presentation is separate from the scientific trainer profile. Report
source/config/assets/dependencies/image affect only derived-output identity.
Structural task/episode/comparison requests use SDK context; provider-owned
configuration remains opaque to core. Canonical storage is mounted read-only at
its host paths so relative media links retain their geometry with independently
configured run and export roots. Browser output kinds require an `index.html`.
Failed rendering leaves earlier builds available. Export-only operation retains
isolated export without requesting the full HTML report.

On 2026-11-30 the public CLI passed both production qualification paths:

- Independent CPU policy/benchmark: three episodes and three task aggregates;
  report, isolated export and exact-image metric replay passed. All **58 canonical
  files** retained identical hashes.
- QuIC: **three optimizer steps**, finalized checkpoint, one native LIBERO
  episode, training/evaluation reports, isolated exports and workflow overview.
  Canonical/checkpoint integrity and exact-image episode/task metric replay
  passed. All **43 evaluation** and **28 training canonical files** retained
  identical hashes. This qualifies pipeline integration, not policy quality.
- A report rendered from a private local copy, then replayed after both its
  original project and registry were removed. A changed task selector forced a
  new HTML render, not only a cache hit. Both paths succeeded with an invalid
  current reporting image override, selecting the exact recorded worker image.

GPU workflow: `plugin-pipeline-smoke_2026-11-30_13-28-49_292fec5829`;
checkpoint: `checkpoint-4da54717e7d2c172298d3aca2195a724`.
Exact recompute image:
`sha256:3aca0453811317f3d451fdff1cdb94fdc3a6b7e2113f1dd50d186aec972cabcd`.
The source-absent report proof used
`sha256:195dbf076d0246ceafbbac5a1a05d2b5b96033bfdd825756a6e934f04a49cf39`.
Local structured evidence, image/source receipts and CLI logs are in
`/tmp/ovlab-phase3-qualification/`; successful GPU artifacts remain in the
configured data root.

Nine production roles built through the standard isolated build script. A fresh
LIBERO native-base build could not obtain Ubuntu package indices: archive and
security endpoints timed out over both tested network paths. Qualification
therefore reused the previously qualified, immutable native base
`sha256:316fa46e761138c52af835189f9b54ec46aa4b5d41588fdebf71ee6629614a0e`
and replaced only current OVLAB packages offline. Its registered plugin recipe
identity, native library pins and upstream source bytes were unchanged. This
qualified image is
`sha256:c03ee1d9ebbc73c12cf14132c1771c7f2519b74ae244b728d7389064c3ad650b`;
its explicit parent/source/build receipt is retained with the evidence. This is
not evidence that a fresh apt-based native build succeeded.

The final regression passed **1579 tests**, with four optional/manual skips;
all **12 QuIC method tests** passed in a separate clean process with the original
CUDA environment. The workflow builder passed **21 Node tests**. Publication,
compatibility, frozen renderer isolation and fixed numerical presentation oracles
are covered; the optional browser automation was unavailable. Temporary CPU
authoring configs and the copied native build context were removed. The qualified
LIBERO refresh is also tagged `ovlab-benchmark-libero:local` for subsequent runs.


## Phase 4 external author qualification and cleanup

The independently packaged examples now demonstrate a usable production path:
`example.trace_length@1.0.0` and a standard-library-only report supporting JSON,
single-run HTML and isolated export. The report declares actual canonical view
schemas separately from its JSON output schema, escapes browser content and
preserves recorded statuses, reasons, method versions and configuration. Its
unsupported workflow/grouped capabilities remain explicit. The developer guide
contains a complete CPU recipe with separately selected local metric/report
config extensions; the final recipe was executed through the public CLI.

Both a local-directory pair and a pair of independent pinned Git projects passed
registration, control checks, CPU evaluation, generic task aggregation, HTML and
isolated export. Each selected a multiplier override of **2.5** and a separate
report settings override. The Git transport qualification used `file://` with
full commits, so it tests pinned Git acquisition without claiming remote GitHub
availability. An unrelated unreachable Git registration remained unselected.

After evaluation, the original metric/report projects, registry and owned Git
cache were removed. With runtime networking disabled and an invalid current
reporting image override, exact episode/task metric replay still agreed. A
changed task selector forced a fresh report render in the recorded image; this
was not only a cache hit. All **58 canonical files per run** remained unchanged.
The final documented recipe independently passed the same canonical, replay,
scoped report and isolated export checks using the final example packages.

Review found a missing early canonical-schema check. New evaluation/training
preflight now rejects report declarations that cannot consume their canonical
view schema before image composition or expensive workloads. A public CLI
negative control confirmed rejection without creating canonical run directories.
Historical report verification still reads recorded inventories without a current
provider, and direct rerender compatibility is checked against actual inputs.

The affected final regression passed **376 tests**, including source acquisition,
wheel packaging, SDK boundaries, HTML escaping, scoped result selection,
publication and CLI/deployment checks. The broader phase 3 regression and its
12 separate QuIC method checks remain the foundation; no scientific method was
changed in this final qualification phase.

The full real CLI GPU matrix passed:

| Case | Workflow | Verified canonical evaluation files |
| --- | --- | --- |
| Vanilla | `modules-vanilla-smoke_2026-11-30_13-37-08_c888a705f0` | 43 |
| Merged LoRA, 4bit inference | `modules-lora4bit-smoke_2026-11-30_13-40-31_0e8dab24ed` | 43 |
| OFT | `modules-oft-smoke_2026-11-30_13-43-27_dd5c2e71a5` | 46 |
| QuIC, including training | Phase 3 workflow above | 43 evaluation + 28 training |

Every case passed workflow/canonical integrity, exact episode/task replay and
report/export verification without changing canonical hashes. All RPC containers
and volumes created by these runs were removed. The two pre-existing stopped
user containers and their volume were preserved. Temporary authoring configs,
CPU base-image tags, the native-refresh alias and generated bytecode caches were
removed. Successful GPU evidence/checkpoints and exact module execution images
and source artifacts remain available for replay. External developer checkouts,
local machine profile and deployment `.env` were preserved.

Structured local/Git/final-recipe evidence, matrix results, negative-control
output and the scoped cleanup receipt are retained under
`/tmp/ovlab-phase4-qualification/`. The initially blocked native fresh build and optional report browser checks
are qualified in the GitHub checkout and browser follow-ups below. Extracting model/benchmark projects into
separate remote repositories is subsequent work; modules already support those
registered source contracts, and generic bundled modules can remain in OVLAB.


### Follow-up review before push

A second review fixed stale workflow overview references after `report auto`:
new isolated and grouped publications now replace complete output records,
including build/provider metadata. Source-absent report replay also accepts an
execution recorded only in an isolated bundle and checks the requested jobs
before launch. Historical bundles do not hide an available modern execution.

The affected regression passed **169 tests**; the final focused gate passed
**22 tests**, including the additional historical-bundle case. A short real CLI
smoke passed export-only replay without source/HTML, a fresh HTML render from the
isolated execution, and training/evaluation workflow export regeneration.
All **58 CPU** and **76 workflow canonical files** retained their hashes.
Temporary report state was restored and the local override removed. Evidence
is retained in `/tmp/ovlab-review-report-20261130/`.


### Clean GitHub checkout and fresh LIBERO build

On 2026-11-30, a separate temporary clone of
`https://github.com/kon0327/ovlab.git`, branch
`feat/benchmark-plugin-architecture`, was checked out at
`25f42d080b370105e3501574563d648cdcde4e0b`. It initially contained no
`external/`, local profile or Compose `.env`. Public `plugin check libero`
passed there without initializing the native runtime.

The unmodified public build helper ran `libero/benchmark` with its standard
isolated Git acquisition. A temporary Docker CLI wrapper added only
`--no-cache` to `docker build`. System packages, all locked Python dependencies,
OVLAB packages and the LIBERO plugin were rebuilt over the registered official
PyTorch base; no existing OVLAB/native-refresh image was used as the parent.
Ubuntu archive/security endpoints were available and the build passed without
changing Dockerfiles or dependency locks. Upstream LIBERO was acquired from
GitHub at `8f1084e3132a39270c3a13ebe37270a43ece2a01` inside the disposable context.

Qualified image: `sha256:0445c1ef30f3369f8caf628afab720767dfff48ffad7d7617aec565d7ec5450f`; retained as `ovlab-benchmark-libero:local`.
Source content SHA-256: `11585ead05d2bff9bd56d9d11fd4288a06a8dbb77e4cc8d0c9d813ed16821779`.
The combined manifest retains `dirty: true` for the locally registered
in-tree plugin project. Its root Git status was empty before/after execution;
the upstream Git source matched its exact commit and had no local edits.

A temporary explicit machine profile and Compose environment then ran the public
CLI from that clone, reusing cached checkpoint weights and the existing qualified
policy/reporting role images. The fresh benchmark image was verified as the
metric evaluation worker's recorded base. One real LIBERO episode executed two
steps with merged-LoRA 4bit inference. Evaluation, workflow integrity, HTML,
isolated export and exact recorded episode/task metric replay all passed.
Workflow: `github-clean-libero-smoke_2026-11-30_20-40-27_4de34875e1`. All **43 canonical evaluation files** retained their hashes.
The clone stayed clean and never materialized its own `external/`.

The temporary clone, isolated upstream checkout and wrapper directory were
removed. Successful canonical/report/module artifacts and exact images remain
available; pre-existing user containers and their volume were preserved.
Build/runtime logs, source and image receipts, copied verification inputs and
cleanup evidence are retained in `/tmp/ovlab-github-build-3krw65zi/`.
This closes the earlier fresh LIBERO build qualification gap. The browser
follow-up below closes the remaining report UI verification item.


### Automated report browser qualification

On 2026-11-30, the previously optional report browser gate passed with real
headless Chromium. The qualified environment is a standalone CPU venv built
from `ovlab-tester` Python 3.10.20, with no inherited site packages and no Torch,
TensorFlow, Transformers or LIBERO installation. Rendering uses the existing
hashed reporting requirements; optional tooling pins pytest 9.1.1,
Playwright 1.65.2 and greenlet 3.5.6. Chromium is **159.0.8154.6** (Playwright
headless-shell revision 1255). No production renderer changes were needed.

All **11 browser tests passed with zero skips** through the new explicit
`deploy/scripts/test-report-browser.sh` command. The complete reporting suite
also passed **55 tests with zero skips** in that same CPU environment. Coverage
includes keyboard reference selection and zero/missing values, mobile table
scrolling, Escape/focus behavior for figure previews, exact small numbers, sparse
series, parameter filtering, mobile stage labels and lazy evaluation/training
and complete-evidence loading.

The explicit gate verifies that Chromium launches before test collection.
Negative controls confirmed failure when either Playwright or its matching
browser is absent, rather than successful execution through skips. Setup and
repeatable commands are documented in the tester environment README; browser
packages and binaries remain outside production images and Git.

A separate real-artifact smoke opened the native LIBERO evaluation report from
the clean GitHub build above and the qualified QuIC training report. Both worked
at a 390-pixel viewport with the browser context offline, without document
horizontal overflow, JavaScript errors or HTTP/HTTPS requests. Episode and
training data loaded only on request.
The evaluate canonical input retained all **43 files** unchanged.
The train canonical input retained all **28 files** unchanged.

The usable browser environment and binary cache are retained under ignored
`.ovlab-env/` for subsequent checks; temporary browser contexts were closed.
Logs, exact package/browser identities, missing-dependency controls and mobile
screenshots are retained in `/tmp/ovlab-browser-qualification/`. Both outstanding
verification items from the module rollout are now closed.


### Standalone plugin repository follow-up

Model/benchmark repository extraction and explicit shared-library Git pins are
implemented in the [plugin extraction log](PLUGIN_EXTRACTION.md). All ten images
and their offline provider controls qualified from a clean GitHub checkout. The
final real QuIC training, checkpoint, LIBERO evaluation, metric recomputation
and report/export integrity gate also passed; details are recorded in the
extraction log. The module rollout evidence above remains unchanged.

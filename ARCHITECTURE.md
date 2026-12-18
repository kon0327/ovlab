# OpenVLABenchmark architecture

This document describes the architecture of OpenVLABenchmark (OVLAB) 0.2.0 as
implemented in the repository. It covers the control plane, benchmark runtime,
isolated policy services, canonical evidence, offline reporting, dataset
management and training. Configuration, contract and wire-protocol versions are
independent of the product version and are identified explicitly below.

Policy and benchmark discovery, owner-specific validation and adapter construction
are delegated to versioned plugins. The common `ovlab.extensions/v1` registry
binds logical projects to local directories or immutable Git commits. Each
`ovlab.extension/v1` manifest declares its category and typed providers. Selected
locks identify portable source/declaration closure separately from materialized
locations; `external/` is an ignored workspace. The developer
contract, lifecycle, example and migration procedure are in
[POLICY_PLUGINS.md](docs/POLICY_PLUGINS.md). Generic evaluation services are generated
from one shared Compose template; policy families do not add branches to the core
resolver or new Compose service stanzas. Specialized training components retain
their own training algorithms and configuration interfaces.

The [extension migration and qualification record](docs/EXTENSION_ARCHITECTURE.md)
tracks the plugin rollout. Metrics and reports use the same catalog through
independent module SDKs; their implementation and real CLI qualification are
recorded in [MODULE_ARCHITECTURE.md](docs/MODULE_ARCHITECTURE.md). The explicit
selection graph is model plugin -> benchmark plugin -> metric modules -> report
module. Registering metadata alone does not qualify a runtime implementation.

## 1. Design goals

OVLAB is a reproducible experimental framework for evaluating OpenVLA-derived
Vision–Language–Action policies, initially against LIBERO. Its architecture is
driven by six rules:

1. **Scientific identity is portable.** Model, checkpoint, dataset, task, seed,
   action protocol and metric definitions are independent of host paths,
   sockets, GPU indices and container tags.
2. **Incompatible runtimes are isolated.** LIBERO and each policy method may use
   distinct dependency stacks and communicate through a small local protocol.
3. **Policy inputs are least-privileged.** Simulator state, success, reward,
   contacts and other evaluation-only signals cannot enter a policy request.
4. **Canonical runs are write-once evidence.** Raw observations, predictions,
   requested/applied actions, signals, metrics and provenance are finalized with
   checksums before offline consumers read them.
5. **Analysis is downstream.** Reporting and export read canonical runs without
   modifying them; derived products are reproducible and replaceable.
6. **Acquisition is explicit.** Runtime services are offline. Network access is
   granted only to explicit host checkpoint resolution or dataset acquisition.

## 2. System context

```mermaid
flowchart TB
    User["Researcher / operator"]
    Repo["OVLAB source repository<br/>code, configs, deployment, tests"]
    External["Pinned external sources<br/>LIBERO, OpenVLA, OpenVLA-OFT, OpenVLA-QuIC"]

    subgraph Host["Host control plane"]
        Launcher["./ovlab launcher"]
        CLI["ovlab-benchctl"]
        Resolver["Config, checkpoint and dataset resolvers"]
        Compose["Docker Compose orchestration"]
    end

    subgraph Runtime["Offline benchmark data plane"]
        Benchmark["LIBERO benchmark container<br/>ExperimentRunner + adapter"]
        RPC[("AF_UNIX socket")]
        Policy["Selected policy container<br/>Vanilla / merged LoRA / OFT"]
    end

    subgraph Offline["Offline evidence plane"]
        Reporting["Reporting container"]
    end

    subgraph Data["External ovlab-data workspace"]
        Checkpoints[("checkpoints/")]
        Datasets[("datasets/")]
        Runs[("runs/evaluate/ canonical evaluation evidence")]
        Exports[("exports/{html,isolated,grouped,overview}/")]
        TrainingRuns[("runs/train/ canonical training evidence")]
    end

    User --> Launcher --> CLI
    Repo --> Launcher
    Repo --> Compose
    External --> Benchmark
    External --> Policy
    CLI --> Resolver --> Compose
    Resolver --> Checkpoints
    Compose --> Benchmark
    Compose --> Policy
    Policy <--> RPC <--> Benchmark
    Datasets -->|read-only| Benchmark
    Checkpoints -->|resolved snapshot, read-only| Policy
    Benchmark -->|write| Runs
    Runs -->|read-only| Reporting
    Reporting --> Exports
    Datasets --> TrainingRuns
    Checkpoints --> TrainingRuns
```

The system is divided into three operational planes:

| Plane | Responsibilities | Must not do |
| --- | --- | --- |
| Host control plane | Parse commands, resolve configuration and resources, verify images, construct Compose projects, supervise cleanup | Run the benchmark loop or model inference |
| Benchmark data plane | Negotiate capabilities, execute deterministic episodes, record traces, evaluate metrics, finalize canonical runs | Download resources or depend on a concrete model implementation |
| Offline evidence plane | Verify runs, recompute metrics, generate reports and exports | Change canonical run evidence or start LIBERO/model inference |

Dataset acquisition and training form a fourth, separately invoked pipeline.
They share managed storage with deployment but never run as part of a benchmark.

## 3. Repository and package boundaries

```text
ovlab/
├── code/
│   ├── packages/      dependency-light contracts and reusable boundaries
│   ├── apps/          CLI composition root and experiment runner
│   └── tests/         unit, contract, integration and marked real tests
├── plugins/           independent policy/benchmark projects and shared model support
├── modules/           independent metric and report projects, defaults and assets
├── config/            tracked OVLAB component defaults (ovlab://)
├── configs/           ignored user component extensions
├── experiments/       ignored user experiment specifications
├── examples/          maintained verification scenarios and integration example
├── deploy/            Dockerfiles, Compose topology, locks and environments
├── external/          ignored materialized sources selected by registered projects
└── ovlab              launcher for the host CLI
```

The Python packages form a layered dependency graph:

```mermaid
flowchart BT
    Config["ovlab-config<br/>strict YAML + document validation"]
    Core["ovlab-core<br/>immutable contracts + compatibility"]
    Bench["ovlab-benchmarks<br/>benchmark SDK + catalog contracts"]
    Libero["ovlab-libero<br/>concrete benchmark + dataset provider"]
    PolicySDK["ovlab-policy-sdk<br/>policy lifecycle boundary"]
    Metrics["ovlab-metrics<br/>generic evaluation and result contracts"]
    MetricSDK["ovlab-metric-sdk<br/>control + runtime boundary"]
    ReportSDK["ovlab-report-sdk<br/>control + read-only rendering boundary"]
    Quantization["quantization-standard<br/>PTQ + QAT providers"]
    StandardMetrics["metrics-standard<br/>scientific methods + defaults"]
    StandardReports["reports-standard<br/>presentation + assets"]
    Common["ovlab-openvla-common<br/>prompt, observation and action codecs"]
    Remote["ovlab-remote-policy<br/>AF_UNIX protocol and proxy"]
    Vanilla["ovlab-openvla-vanilla"]
    Lora["ovlab-openvla-lora-merged"]
    OFT["ovlab-openvla-oft"]
    QuIC["ovlab-openvla-quic"]
    Runner["ovlab-runner<br/>execution, recording and artifacts"]
    Benchctl["ovlab-benchctl<br/>composition root and CLI"]

    Bench --> Core
    Libero --> Bench
    Libero --> Core
    Benchctl --> Config
    PolicySDK --> Config
    PolicySDK --> Core
    Quantization --> PolicySDK
    Metrics --> Core
    MetricSDK --> Metrics
    StandardMetrics --> Core
    StandardMetrics --> MetricSDK
    StandardMetrics --> Metrics
    StandardReports --> ReportSDK
    StandardReports -->|verified evidence| Runner
    Runner --> ReportSDK
    Benchctl --> MetricSDK
    Benchctl --> ReportSDK
    Common --> Core
    Remote --> Core
    Remote --> PolicySDK
    Vanilla --> Core
    Vanilla --> PolicySDK
    Vanilla --> Common
    Lora --> Vanilla
    Lora --> Common
    Lora --> Remote
    OFT --> Core
    OFT --> PolicySDK
    OFT --> Common
    OFT --> Remote
    QuIC --> Core
    QuIC --> PolicySDK
    QuIC --> Remote
    Runner --> Core
    Runner --> Bench
    Runner --> PolicySDK
    Runner --> Metrics
    Benchctl --> Runner
    Benchctl --> Bench
    Benchctl --> Metrics
    Benchctl --> Remote
```

The [architecture checks](code/tests/unit/test_architecture.py) inspect static
imports inside functions as well as module-level imports, verify declared
package dependencies and reject cycles. Dynamic extension entrypoints are
covered by separate installation and integration tests.

- `ovlab-config` provides dependency-free strict YAML and scalar validation.
  Schema definitions and public error types stay with their respective owners.
- `ovlab-core` defines the common data contracts and artifact identities.
- `ovlab-benchmarks` and `ovlab-policy-sdk` are independent peers. Neither
  adapter boundary depends on the other.
- `ovlab-runner` depends only on abstract benchmark/policy boundaries. It has no
  OpenVLA, LIBERO import or transport-specific branch in its rollout loop.
- `ovlab-remote-policy` makes a remote policy look like an ordinary
  `PolicyAdapter`; model-specific code remains behind the service boundary.
- `ovlab-benchctl` is deliberately the top-level composition root. It converts
  YAML documents into owner-defined settings and selects providers through the
  common catalog. Core SDKs and plugin control contracts do not import it.
- `ovlab_benchmarks.plugin` provides standard-library control hooks;
  `ovlab_benchmarks.catalog` provides typed task/capability utilities. Concrete
  LIBERO control/runtime/configuration/renderer code belongs to the standalone `ovlab-plugin-libero` project.
- Policy API `"2"` consumes canonical `BenchmarkContext`, containing identity,
  capabilities, selected task identity and explicit method claims. A model
  integration never reads a peer's YAML; standalone serving receives no peer.
- Task catalogs contain portable descriptions. Concrete projects bind native
  task handles/initial states at runtime and recheck their capabilities and
  selected task identities against the declared contract.
- Metric/report SDK control imports use only the standard library. Numerical
  and presentation dependencies load in their selected runtime workers.
- `quantization-standard` implements PTQ and QAT. The policy SDK owns protocols,
  geometry and storage validation. The selected model plugin supplies target
  layers, calibration inputs and training objectives.
- `metrics-standard` owns scientific algorithms and typed method settings;
  `ovlab-metrics` owns generic requirements, scheduling and result validation.
- `reports-standard` owns concrete presentation for evaluation, training and
  comparisons. `ovlab-runner` owns canonical readers, bounded staging, immutable
  publication and verification without loading a renderer. The public
  `ovlab_runner.evidence` interface is the report provider's read boundary.
- The evaluation planner produces one `EvaluationPlan`. Its Compose and engine
  backends are independent consumers. Benchmark plugins declare placement
  support and renderer diagnostics. The host checks device reservations and
  scientific identity before dispatch.
- The host resolves `ovlab.extensions/v1` through one registry selection path.
  An installed worker receives the selected `ovlab.runtime-catalog/v1` when
  frozen source identities are required. The internal catalog cannot register
  new providers.


## 4. Configuration architecture

Portable experiments are strict YAML documents. An experiment references one
benchmark, policy, metric set, protocol, action interface, artifact store and
resource registry. Reuse is explicit through relative `extends`; mappings
deep-merge, while scalars and sequences replace their parent values.

```mermaid
flowchart LR
    Experiment["experiment YAML"]
    Components["benchmark / policy / metrics / protocol<br/>action interface / artifact store"]
    Registry["portable resource registry<br/>repositories, revisions, hashes"]
    ExecProfile["renderer execution profile"]
    Local["gitignored local profile<br/>paths and devices"]
    Env["explicit diagnostic environment overrides"]
    Strict["strict YAML parser + exact schemas"]
    Resolve["ConfigResolver"]
    Scientific["scientific_config<br/>SHA-256"]
    Execution["execution_config<br/>SHA-256"]
    Bundle["minimal read-only config bundle<br/>independent bundle SHA-256"]

    Experiment --> Strict
    Components --> Strict
    Registry --> Strict
    Strict --> Resolve
    ExecProfile --> Resolve
    Local --> Resolve
    Env --> Resolve
    Resolve --> Scientific
    Scientific --> Execution
    ExecProfile --> Execution
    Local --> Execution
    Resolve --> Bundle
```

The resolver rejects unknown keys, duplicate keys, aliases, tags, traversal,
inheritance cycles and incompatible component references. It also verifies the
shared action and observation interfaces before any simulator or model import.

### 4.1 Identity boundaries

| Included in scientific identity | Execution-only | Derived-only |
| --- | --- | --- |
| Experiment identity and tags | Resolved host resource paths | Report profile and template bundle |
| Benchmark suite/tasks and protocol | Docker profile and image/runtime provenance | Report build ID |
| Seeds, rollouts and action-chunk mode | Renderer backend and device | Export selection and template |
| Policy method, checkpoint repository/revision/hashes | GPU/device mapping and socket placement | Plot/rendering implementation |
| Normalization, prompt and action-codec identities | Local machine profile | Derived/output paths |
| Metric IDs, versions and configurations | Config-bundle mount details | Generation timestamps |

The current scientific document contains the composed portable resource
registry. Host paths, renderer settings and device choices are excluded. The
execution document contains the scientific document plus resolved resources and
deployment settings. Reporting configuration is outside both benchmark hashes
and receives its own deterministic derived identity.

`ConfigBundleBuilder` collects only the transitive configuration closure needed
by a deployment, inventories every file with SHA-256, materializes it in a
temporary directory with read-only files and mounts it at
`/opt/ovlab/configs:ro`. Adding a new experiment YAML does not require rebuilding
runtime images.

## 5. Production benchmark topology

Production execution uses a selected policy provider and benchmark provider.
The policy owns its model image, checkpoint needs and runtime resources. The
benchmark owns its image/build role, execution environment, renderer, mounts
and GPU requirements. The orchestrator combines the pair using the shared
Compose template and verifies both image identities before container startup.
Adding a model does not assign a benchmark image or renderer to that model.

```mermaid
flowchart LR
    subgraph B["Benchmark container"]
        CLI_B["ovlab run"]
        Runner["ExperimentRunner"]
        BA["LiberoBenchmarkAdapter"]
        Remote["RemotePolicyAdapter"]
        Recorder["EpisodeRecorder"]
        Metric["MetricEvaluator"]
        CLI_B --> Runner
        Runner --> BA
        Runner --> Remote
        Runner --> Recorder
        Runner --> Metric
    end

    subgraph V["Compose-owned volume"]
        Sock[("/run/ovlab/policy.sock<br/>mode 0600")]
    end

    subgraph P["Policy container"]
        Service["PolicyService"]
        Adapter["Concrete PolicyAdapter"]
        Runtime["OpenVLA / OFT runtime"]
        Service --> Adapter --> Runtime
    end

    Libero[("LIBERO datasets/assets RO")] --> BA
    Remote <--> Sock <--> Service
    Checkpoint[("one resolved checkpoint RO")] --> Runtime
    Recorder --> Run[("canonical run RW")]
    Metric --> Run
```

The benchmark container never receives model weights. The policy container
never receives LIBERO datasets, simulator state or run storage. Both services
run as UID/GID `10001:10001`, with a read-only root filesystem, dropped Linux
capabilities, `no-new-privileges` and no network. The private socket volume is
removed with the project.

EGL is the unattended renderer. The benchmark process applies `MUJOCO_GL=egl`
and `MUJOCO_EGL_DEVICE_ID` before importing MuJoCo, Robosuite or LIBERO. The GLFW
overlay uses `MUJOCO_GL=glfw`, removes the EGL device variable and mounts the X11
socket read-only; it requires a live display server and is not a headless
replacement for EGL.

## 6. Deployment lifecycle

```mermaid
sequenceDiagram
    actor U as Operator
    participant C as Host ovlab CLI
    participant R as Resolvers
    participant D as Docker Compose
    participant P as Policy service
    participant B as Benchmark runner
    participant S as runs/
    participant O as Reporting service

    U->>C: run experiment.yaml
    C->>R: validate experiment, profile and renderer
    R-->>C: minimal config bundle identity
    C->>C: prepare host roots and verify image contracts/source manifests
    C->>R: resolve and verify pinned checkpoint
    R-->>C: one immutable host snapshot + container path
    C->>D: compose config preflight
    C->>D: up selected policy and benchmark
    D->>P: start offline with checkpoint RO
    P->>P: load provider/model, then bind AF_UNIX socket
    D->>P: protocol-aware health check
    D->>B: start after policy is healthy
    B->>P: initialize + capability handshake
    loop tasks, rollouts and steps
        B->>P: reset_episode / predict
        P-->>B: canonical action prediction
        B->>B: apply action through LIBERO and record evidence
    end
    B->>S: finalize trace, metrics, videos, checksums and run manifest
    B->>P: close
    C->>D: inspect service exit codes and down --volumes
    C->>C: require exactly one new canonical run
    C->>O: publish report and isolated export
    O->>S: read-only verification
    O-->>C: derived/export publication result
    C-->>U: run, checkpoint, cleanup and postprocessing summary
```

The host orchestrator owns bounded startup, execution, status inspection and
project-scoped teardown. A benchmark failure does not trigger global Docker
cleanup. A reporting failure is reported after teardown and cannot change the
status or contents of an already completed canonical run.

## 7. Core contracts and information boundary

The central in-memory vocabulary consists of immutable typed objects:

- lifecycle identities: `RunContext`, `TaskContext`, `EpisodeContext`,
  `StepContext` and their validated IDs;
- instructions: authoritative text, source, timestamp and supersession;
- policy observations: named images and named proprioceptive vectors;
- evaluation signals: named values with `policy_visible`, `evaluation_only` or
  `privileged` access;
- actions: `RawPolicyOutput` → `ActionPrediction` → `ExecutedAction`;
- capabilities: benchmark production/acceptance and policy requirements/output;
- `EpisodeTrace`: the finalized episode evidence, separate from metric results.

```mermaid
flowchart LR
    Sim["LIBERO / simulator"]
    Map["Benchmark observation and signal mapping"]
    PolicyObs["PolicyObservation<br/>named RGB + declared proprioception"]
    Eval["SignalValue channel<br/>reward, success, privileged evidence"]
    Wire["Strict RPC prediction schema"]
    Model["Policy adapter"]
    Raw["RawPolicyOutput"]
    Pred["ActionPrediction [H,D]"]
    Exec["ExecutedAction<br/>requested + applied"]
    Trace["EpisodeTrace"]
    Metrics["Offline MetricResult"]

    Sim --> Map
    Map --> PolicyObs --> Wire --> Model
    Map --> Eval
    Model --> Raw --> Pred --> Exec --> Sim
    PolicyObs --> Trace
    Eval --> Trace
    Raw --> Trace
    Pred --> Trace
    Exec --> Trace
    Trace --> Metrics
```

The RPC protocol is `ovlab-policy-rpc/2.0.0`, transported as canonical JSON in
a four-byte network-order length-prefixed frame over AF_UNIX or TCP. It enforces frame
and array size limits, exact keys, request IDs, episode IDs, step freshness,
shape/layout/dtype declarations and duplicate rejection.

Requests carry named images and proprioception with their declared numeric
types, shapes, encodings, units and timestamps. Predictions retain the declared
ActionSpec dimensions, numeric type and gripper convention. Payloads carry only
lifecycle identifiers, the authoritative benchmark instruction and declared policy input.
Reward, success, arbitrary observation metadata, contacts, object poses and
simulator state are not representable in the prediction schema.

The initialization handshake returns capabilities, action specification, model
identity, normalization identity, prompt-template identity, action-codec
identity, runtime/component versions and an optional generic method descriptor.
The runner performs no Vanilla/LoRA/OFT-specific negotiation.

## 8. Runner and episode execution

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> CONNECTED: initialize + negotiate
    CONNECTED --> RUNNING: run
    RUNNING --> COMPLETED: all selected work finalized
    RUNNING --> FAILED: unrecoverable error
    CREATED --> FAILED: connection failure
    COMPLETED --> CLOSED: close
    FAILED --> CLOSED: close
```

Connection initializes both adapters, negotiates capabilities, validates the
selected task IDs, resolves metric plug-ins and checks whether the recording
policy can satisfy required metric inputs. An incompatibility prevents reset.

For each selected task and rollout, the runner deterministically derives the
episode seed from the base seed, stable task identity/order and rollout index.
The episode loop is synchronous:

1. reset policy and benchmark with the same `EpisodeContext`;
2. record the initial observation and evaluation signals;
3. obtain a prediction when the execution policy requires replanning;
4. select exactly one action from the prediction horizon;
5. let the benchmark return both requested and actually applied actions;
6. record timing, signals and the next observation;
7. stop on success/failure/truncation or apply the configured error policy;
8. finalize the trace before evaluating and storing metrics.

Supported chunk execution modes are:

| Mode | Behavior |
| --- | --- |
| `RECEDING_HORIZON` | Predict every step and execute element 0 |
| `OPEN_LOOP_CHUNK` | Execute the complete returned horizon before replanning |
| `FIXED_REPLAN_INTERVAL` | Execute at most the configured first `K` actions |

Termination or an instruction change discards pending actions. The trace stores
which chunk offsets were executed and which were discarded. Every applied action
retains its prediction ID and selected chunk index.

Timing is separated into model inference measured and synchronized inside the
policy service, actual RPC round-trip measured by the runner-side proxy, action
application time and complete runner closed-loop step time. None is inferred
from another.

## 9. Policy implementations

| Policy family | Runtime image/profile | Observation contract | Output |
| --- | --- | --- | --- |
| OpenVLA Vanilla | `ovlab-policy-openvla`, `openvla` | Primary HWC uint8 RGB + instruction | Single canonical float32 `[1,7]` action |
| Merged OpenVLA-LoRA | `ovlab-policy-openvla`, `openvla` | Same as Vanilla; method provenance retained | Single action; optional 4-bit runtime loading |
| OpenVLA-OFT | `ovlab-policy-openvla-oft`, `oft` | Primary + wrist RGB, 8-D proprioception, instruction | Native action chunk, horizon 8 |
| QuIC-PEFT / QuIC-WC | Contract/provider skeletons | Descriptor-defined | Experimental; no production Compose profile yet |

`ovlab-openvla-common` owns the prompt, canonical RGB checks, immutable model
source identity and action codecs. Concrete policy adapters load the model once,
preprocess observations, invoke the model and perform the decoded-to-LIBERO
conversion exactly once. The shared LIBERO `ActionSpec` is 7-D normalized
OSC_POSE: translation indices 0–2, axis-angle rotation 3–5 and gripper index 6
with `CLOSED_POSITIVE` convention and bounds `[-1,1]`.

The full-weight Vanilla, merged-LoRA and OFT references are methodologically
distinct. A merged LoRA artifact retains LoRA provenance but has no active PEFT
adapter at inference. Quantized merged-LoRA inference is not an unmerged QLoRA
training result. QuIC descriptors must not be treated as runnable merely because
they can be validated in descriptor mode.

## 10. Canonical artifacts

The filesystem store maps public IDs to safe hashed directory keys and publishes
files through temporary siblings and atomic rename. Existing finalized files are
never overwritten through the store API.

```text
ovlab-data/runs/evaluate/<experiment>_<YYYY-MM-DD_HH-MM-SS>_<hash>/
├── manifest.started.json
├── source_config.yaml
├── resolved_config.yaml
├── plan.json
├── connection.json
├── tasks/<task-key>/
│   ├── metrics.task.json
│   └── episodes/<episode-key>/
│       ├── trace.json
│       ├── events.jsonl
│       ├── arrays/*.npy
│       ├── trace.finalized.json
│       ├── metrics.episode.json
│       ├── metadata.json
│       ├── video.mp4
│       ├── video.json
│       └── finalized.json
├── integrity.json
├── reports/
│   ├── report.json
│   └── report.txt
└── manifest.completed.json | manifest.failed.json
```

Large arrays are stored as non-pickle `.npy` files referenced by relative path,
shape, dtype and SHA-256. The reader rejects missing, modified or escaping
references. Metrics are stored only after raw trace finalization. Run
finalization generates canonical H.264/AVC `yuv420p` fast-start videos, builds
the whole-run integrity inventory and publishes exactly one final manifest.

`metadata.json` is a human-readable episode index, not a source of truth. It
links back to the trace, metric results and resolved configuration and summarizes
experiment, scenario, environment details where available, mission, model,
checkpoint, timestamps and outcome.

The immutability guarantee is application-level write-once publication plus
complete checksum verification; it does not rely on silently editing files or
on a database transaction.

## 11. Metrics, reporting and exports

`ovlab-metrics` evaluates explicitly selected metric modules from an
`EpisodeTrace`, using a scope-aware dependency graph. Results include
metric ID/version, scope, status, value, unit, sample count, full typed
configuration and its hash. Expected absence is explicit:

```text
status = unavailable
value  = null
```

For example, collision remains unavailable unless a mapped semantic LIBERO
collision signal exists. The framework does not infer collision from arbitrary
contacts or substitute zero. Task aggregation rejects incompatible identities
instead of mixing them.

```mermaid
flowchart LR
    Run["finalized canonical run"]
    Verify["checksum + schema verification"]
    Recompute["exact recorded metric image + artifact"]
    Compare["complete MetricResult equality"]
    Report["selected report module + generic publisher"]
    Isolated["isolated run/episode export"]
    Grouped["explicit grouped comparison"]
    Derived["exports/evaluate/html/<run>/<build>"]
    Exports["exports/evaluate/isolated or grouped"]

    Run --> Verify
    Verify --> Recompute --> Compare
    Verify --> Report --> Derived
    Verify --> Isolated --> Exports
    Verify --> Grouped --> Exports
```

The selected reporting image mounts `runs/` read-only and has write access only
to `exports/`. The standard module's HTML reports use
interactive SVG charts with labeled axes, cursor inspection, zoom/pan and
descriptive statistics. Report build identity includes canonical inputs,
normalized settings, source/config lock, assets, SDK/publisher contracts,
request context and exact execution image. Report configuration does not change
scientific identity or policy/training images. Durable artifacts retain selected
code; workers never acquire Git sources or install packages. Exact offline
metric replay compares both recorded episode and task results and never falls
back to current implementations. Integrity verification needs no renderer.

Isolated exports cover one run or one episode. Grouped exports are created only
on explicit request and can select all runs, the same model or a manual run set.
Both publish metadata and file inventories atomically. They do not become part
of the canonical run.

## 12. Managed data and checkpoint resolution

```text
ovlab-data/
├── checkpoints/
│   ├── huggingface/       verified snapshots managed by OVLAB
│   ├── local/             unpublished/custom artifacts
│   └── checkpoint-*/      finalized training outputs
├── datasets/
│   └── <provider>/<name>/<version>/
├── runs/
│   ├── train/          training evidence and staged checkpoints
│   └── evaluate/       benchmark traces, videos, metrics and provenance
└── exports/
    ├── isolated/
    ├── grouped/
    ├── derived/
    └── interactive/
```

An experiment names a logical checkpoint ID. The portable registry binds that
ID to repository, immutable revision, aggregate digest and file inventory. The
host resolver checks, in order:

1. the global Hugging Face cache;
2. an optional local-profile path;
3. the OVLAB-managed Hugging Face cache;
4. a pinned download into managed storage, unless `--offline` was requested.

Files are verified before Docker starts. Reusable global-cache blobs may be
materialized with hard links rather than copied. The policy container always
sees `/checkpoints/resolved/<checkpoint-id>` and cannot determine the original
host location. Artifact identity affects the scientific hash; discovery source
and host path are execution provenance.

Dataset publication follows a similar identity discipline. A ready dataset is
stored below `<provider>/<name>/<version>`, with exact source revision, content
identity, preparation recipe and per-file hashes in its manifest. Local imports
are copied into controlled storage. Only explicit `dataset fetch` receives
network access; list, inspect, prepare and verify run offline.

## 13. Training architecture

Training and evaluation share the `runs/` root, with separate `train/` and
`evaluate/` subdirectories.

```mermaid
flowchart LR
    Profile["strict training profile"]
    Planner["TrainingPlanner<br/>identity + capability + GPU preflight"]
    Dataset[("verified prepared dataset RO")]
    Base[("verified base checkpoint RO")]
    Trainer["offline training container<br/>GPU, one writable run"]
    Staging[("runs/train/.../staging-checkpoints")]
    Finalizer["networkless checkpoint finalizer<br/>no GPU"]
    Registry[("immutable checkpoint bundle")]

    Profile --> Planner
    Dataset --> Planner
    Base --> Planner
    Planner --> Trainer
    Dataset --> Trainer
    Base --> Trainer
    Trainer --> Staging
    Staging --> Finalizer --> Registry
```

The host validates the profile, resolves the dataset and base model, checks the
training image role and available GPU resources, then creates a canonical
training-run directory. The trainer has no network, reads the prepared dataset
and base checkpoint read-only and writes only its run/staging directory.

A separate dataset/finalizer image validates staged safetensors and atomically
publishes a content-derived `checkpoint-<32 hex>` bundle. Failed or interrupted
training remains evidence but is not deployable. Current production training
supports the OpenVLA reference full/PEFT schema, with unquantized LoRA as the
implemented PEFT method; QuIC and QLoRA training are outside the current path.

## 14. Reproducibility and security controls

| Concern | Architectural control |
| --- | --- |
| Dependency drift | Registered Git commits and local content hashes, base-image digests, Python lock files and source manifests |
| Resource drift | Registry revisions, sizes and SHA-256 verification before use |
| Configuration drift | Strict schemas, explicit composition, two hashes and a config-bundle digest |
| Accidental privileged input | Separate observation/signal types plus an exact RPC schema |
| Action ambiguity | Shared `ActionSpec`, requested/applied split and codec identity |
| Runtime contamination | Separate benchmark, OpenVLA, OFT, reporting, dataset and training images |
| Network dependence | `network_mode: none` for runtime/reporting/training; explicit acquisition only |
| Artifact mutation | Exclusive/atomic writes, finalization markers and whole-run integrity inventory |
| Cleanup leaks | Owned Compose project, bounded lifecycle, close operations and volume teardown |
| Misleading metrics | Typed availability states and complete offline equality comparison |

Contract compatibility is currently `OVLAB_CONTRACT_VERSION = 0.1.0`. Product
and package version is 0.2.0. Changing one does not implicitly change the other.
Persistence schemas, CLI JSON envelopes, config bundles, reports and RPC each
carry their own explicit version.

## 15. Extension points

### Add a benchmark

1. Register a project with an `ovlab.extension/v1` manifest and a qualified
   `kind: benchmark` provider implementing `BenchmarkPlugin` API `"1"`.
2. Own its configuration, stable task catalog, observation/action capabilities,
   native bindings and signal registry; expose a canonical peer context.
3. Implement `BenchmarkAdapter` without policy-package dependencies. Map
   privileged/evaluation data only to `SignalValue`.
4. Declare lightweight deployment requirements, execution profiles, sources,
   recipes and locks in the project; keep native imports lazy.
5. Check static compatibility and initialized capability/task bindings, then
   qualify the public pipeline through canonical metrics/report/export.

### Add a policy method

1. Implement `PolicyAdapter` using the shared core contracts.
2. Reuse `ovlab-openvla-common` prompt, observation and action semantics where
   applicable.
3. Expose a generic method descriptor and immutable checkpoint identity.
4. Serve it through `PolicyService`; do not add model-specific runner logic.
5. Declare its policy deployment requirements and qualify it with a separately
   selected benchmark through the shared Compose template.

### Add a metric

1. Create an independent module project implementing `ovlab-metric-sdk`.
2. Declare trace/signal/sample requirements and typed configuration.
3. Return an explicit status for missing, insufficient or irrelevant evidence.
4. Register its local directory or pinned Git commit through `ovlab module
   register`, select its config explicitly and test online/offline result equality.

### Add a report or export

Create an independent module project implementing `ovlab-report-sdk`, declaring
canonical/result compatibility, profiles, assets and supported output kinds.
Read verified canonical views, write only into provided staging and return the
complete output inventory. Core publishes and verifies the bundle. The
[module developer guide](docs/MODULES.md) documents registration, local config
extensions, isolated builds and source-absent execution.

## 16. Current constraints

- The experiment runner is synchronous and single-policy; it does not schedule
  parallel benchmark workers or resume a partial run.
- Production deployment has smoke coverage for Vanilla, merged LoRA, OFT and
  QuIC; bounded smoke episodes do not establish model quality.
- Run-scope metric persistence and module-owned native build products are not
  yet qualified. Their explicit limitations are in the module developer guide.
- GLFW requires a display server. EGL remains the supported unattended path.
- Real evaluation and training require locally available compatible GPU,
  checkpoint and dataset resources.

## 17. Source landmarks

| Area | Primary implementation |
| --- | --- |
| Public CLI | `code/apps/benchctl/src/ovlab_benchctl/cli.py`, `command_parser.py`, `command_protocol.py` and `cli_commands/` |
| Strict YAML and validation | `code/packages/ovlab-config/src/ovlab_config/` |
| Composition and hashes | `code/apps/benchctl/src/ovlab_benchctl/resolver.py` |
| Evaluation planning and dispatch | `code/apps/benchctl/src/ovlab_benchctl/evaluation_plan.py`, `evaluation_preparation.py` and `deployment.py` |
| Execution backends | `code/apps/benchctl/src/ovlab_benchctl/compose_execution.py` and `evaluation_execution.py` |
| Workflow plans and recovery | `code/apps/benchctl/src/ovlab_benchctl/workflow_plan.py`, `experiment_workflow.py` and `workflow_resume.py` |
| Quantization algorithms | `modules/quantization-standard/src/ovlab_quantization_standard/` |
| Checkpoint resolution | `code/apps/benchctl/src/ovlab_benchctl/checkpointing.py` |
| Dataset lifecycle and isolation | `code/apps/benchctl/src/ovlab_benchctl/datasets.py` and `dataset_launch.py` |
| Training ownership | `code/apps/benchctl/src/ovlab_benchctl/training_deployment.py` |
| Core contracts | `code/packages/ovlab-core/src/ovlab_core/contracts/` |
| Capability negotiation | `code/packages/ovlab-core/src/ovlab_core/compatibility.py` |
| Extension catalog/selected lock | `code/apps/benchctl/src/ovlab_benchctl/extensions.py` |
| Benchmark SDK | `code/packages/ovlab-benchmarks/src/ovlab_benchmarks/` |
| LIBERO project/adapter | [`ovlab-plugin-libero`](https://github.com/kon0327/ovlab-plugin-libero) manifest and `src/ovlab_libero/` |
| RPC protocol/service | `code/packages/ovlab-remote-policy/src/ovlab_remote_policy/` |
| Runner and episode loop | `code/apps/runner/src/ovlab_runner/runner.py`, `execution.py` |
| Trace persistence | `code/apps/runner/src/ovlab_runner/artifacts/` |
| Metric SDK/services | `code/packages/ovlab-metric-sdk/`, `code/packages/ovlab-metrics/src/ovlab_metrics/` |
| Standard scientific methods | `modules/metrics-standard/` |
| Report SDK/presentation | `code/packages/ovlab-report-sdk/`, `modules/reports-standard/` |
| Canonical readers/publication/verification | `code/apps/runner/src/ovlab_runner/canonical_readers.py`, `report_publication.py`, `report_verification.py` |
| Runtime topology | `code/apps/benchctl/src/ovlab_benchctl/plugins/compose-template.json` |
| Portable experiments | `examples/experiments/` and ignored user `experiments/` |
| Resource identities | Plugin-owned `configs/registry/default.yaml` and explicit user catalogs |
| External source pins | Project-owned `ovlab.extension/v1` manifests, registered through `ovlab.extensions/v1`, and selected `ovlab.extension-lock/v1` snapshots |

# ovlab-benchctl

OVLAB's composition and orchestration layer owns configuration resolution,
experiment scheduling, checkpoint acquisition, container lifecycle and evidence.
Model implementations and their runtime dependencies belong to registered plugin
projects. Plugins connect through the policy SDK; core configuration does not
select a concrete model implicitly.

## Configuration ownership

| Reference | Owner |
| --- | --- |
| `ovlab://protocols/default.yaml` | Generic OVLAB defaults under `config/`, alongside interfaces and artifacts. |
| `plugin://openvla/policy/default.yaml` | Defaults in a registered plugin project. |
| `plugin://libero/benchmark/default.yaml` | Benchmark defaults in the LIBERO project. |
| `module://metrics-standard/metric-set/default.yaml` | The metric module's explicit default 11-method selection. |
| `policy/my-model.yaml` | An explicit user extension under ignored `configs/`. |
| `experiments/my-study.yaml` | An ignored user experiment selected by path. |

Plugin defaults use separate `policy`, `deploy`, `registry`, `train` and
`evaluate` categories. Train/evaluate defaults may be partial: experiments add
dataset, benchmark, metric, protocol and artifact choices before validation.
The maintained verification scenarios live in `examples/experiments/`.

The strict YAML subset rejects duplicate/unknown keys, anchors, aliases, tags,
multi-document files and reference traversal. Relative `extends` stays within
its configuration origin; explicit `plugin://`, `module://` and `ovlab://`
references cross origins. Mappings merge recursively; sequences and scalars
replace their parent.

A `metric_set` maps user aliases to metric `config` references with explicit
`enabled` and `required` flags. The standard module registers 13 methods; its
default selects 11. Users can `extends` a metric config to override provider-owned
`settings`, then select it from an extended metric set. Resolution records finite
normalized JSON settings, exact method versions and selected provider/source
locks. Dependencies must be explicitly selected with compatible scopes and exact
method versions; aliases do not change scientific identities.

`ConfigResolver.resolve()` composes complete documents, resolves checkpoint,
device and artifact resources through an explicitly selected machine profile,
and checks action/observation compatibility. Scientific hashes exclude resolved
machine paths/devices and renderer choices; execution hashes include them.
Renderer profiles are `plugin://libero/execution/egl.yaml` and
`plugin://libero/execution/glfw.yaml`. `MUJOCO_GL` and `MUJOCO_EGL_DEVICE_ID` remain
explicit diagnostic overrides and enter execution provenance.

Docker deployments freeze the selected transitive configuration closure and
required plugin control code into a deterministic read-only bundle. Both workers
receive the same bundle. Checkpoints are verified separately and mounted
read-only; large weights stay outside plugin Git projects and runtime images.
The host freezes selected metric modules and composes evaluation and recompute
images over their role bases. Numerical module dependencies are installed during
image builds and execute in the selected workers; they are not added to the host
control environment or policy image. Workers validate factory identity, scopes,
requirements, normalized config and each result before canonical persistence.

## CLI and developer workflow

From the repository root:

```bash
./ovlab plugin list
./ovlab plugin inspect openvla
./ovlab plugin check openvla
./ovlab run examples/experiments/openvla-eval.yaml --plan
./ovlab run examples/experiments/openvla-oft-eval.yaml --plan
./ovlab run examples/experiments/plugin-pipeline-smoke.yaml --verify
./ovlab run examples/experiments/plugin-pipeline-smoke.yaml
./ovlab run EXPERIMENT_ID_OR_HASH --verify
./ovlab report EXPERIMENT_ID_OR_HASH
./ovlab report recompute EVALUATION_RUN_ID
./ovlab data list runs --detail
./ovlab deploy run plugin://openvla/deploy/default.yaml --dry-run
```

`ovlab run` accepts a training profile, evaluation document or hierarchical
workflow. `--plan` and configuration `--verify` resolve and validate without
starting workloads. Verification of a stored experiment checks its canonical
phase evidence and checkpoint bindings. Persistent model services use `deploy`;
`deploy serve` runs a foreground service and `deploy connect` checks its
compatibility with an explicit experiment. Plugin commands select project IDs;
variants and supported options appear in `plugin inspect`. `report recompute`
audits the complete recorded episode and task result sets without modifying
canonical data. It requires the run's exact recorded recompute image, artifact,
source/config locks and method versions; it never substitutes a latest module
or host runtime. Historical runs without those locks retain canonical integrity
verification, but exact module replay is unavailable. Report publication selects
its own `reporting.config`, freezes a separate report closure and executes it in
a composed reporting image. Verification reads recorded inventories without
loading a renderer. See
[CLI_README.md](CLI_README.md) for selectors, transport and configuration modes.

`OVLAB_LOCAL_PROFILE` or the explicit profile option selects machine settings;
the fallback is ignored `configs/local/profile.yaml`. `OVLAB_EXECUTION_PROFILE`
can select a renderer profile. `ResolvedExperimentConfig.write()` writes a
deterministic resolved configuration and refuses to overwrite existing evidence.

Human output is the default. `--json` writes one versioned JSON document to
stdout; diagnostics use stderr. Exit codes are:

| Code | Meaning |
| ---: | --- |
| 0 | Success |
| 2 | Command-line usage error |
| 3 | Configuration or validation error |
| 4 | Policy/provider unavailable or incomplete |
| 5 | Service, protocol or capability error |
| 6 | Benchmark/runtime failure |
| 7 | Run/trace integrity failure |
| 8 | Offline metric recomputation failure |
| 130 | Interrupted by SIGINT or SIGTERM |

Install the host environment following [ENVIRONMENT.md](../../../ENVIRONMENT.md).
The [plugin contract](../../../docs/POLICY_PLUGINS.md) documents extension hooks;
[the workflow guide](../../../docs/EXPERIMENT_WORKFLOW.md) describes composition,
checkpoint handoff, scheduling and immutable evidence.

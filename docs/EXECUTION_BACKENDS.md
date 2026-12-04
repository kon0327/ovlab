# Execution backend implementation

The plugin owns runtime requirements. OVLAB selects an execution engine, checks
its capabilities, resolves artifacts and resources, connects endpoints, and owns
only the processes it starts. Scientific model/benchmark configuration stays
independent of execution placement. Build recipes remain OCI/Docker initially;
an execution engine may consume the resulting OCI image or an explicitly pinned
SIF artifact. A SIF is identified by its own hash, not by an assumed Docker ID.

## Stages and acceptance

1. Add a dependency-free execution SDK: immutable resource, artifact, endpoint,
   requirements and launch contracts. Add capability negotiation with descriptive
   rejection, engine registration, and validated execution bindings. Review and
   unit-test constraints and source/scientific identity separation.
2. Adapt existing plugin declarations through one compatibility boundary; make
   Docker/Compose consume negotiated requirements. Preserve existing default
   behavior and qualify the independent CPU evaluation/report pipeline.
3. Add external policy bindings and actual TCP evaluation. Check capabilities and
   configured checkpoint identity, record the endpoint/ownership, and never stop
   an externally owned service. Test incompatible peers and cleanup failures.
4. Add Apptainer process execution and pinned SIF handling using the same launch
   contract. Test argument/mount/environment handling and actual execution where
   the host supports it. Qualify a managed policy connected to a benchmark over
   TCP. Missing capabilities fail before processes start; plans do not claim
   runtime qualification. Native GPU and cluster scheduling remain separate gates.

Each stage receives a second review, focused tests and a commit. Retain receipts,
remove only task-owned resources, and do not modify historical run artifacts or
managed plugin source caches. Existing build and module-artifact identities must
remain verified: alternative execution cannot bypass those checks.

## Boundaries

- Runtime requirements belong to public SDKs, without Docker/Compose objects.
- An engine compiles a neutral launch request and manages its own process.
- The execution coordinator negotiates endpoints and owns dependency order,
  readiness, canonical-output checks, provenance and cleanup.
- Docker Compose is the current default backend; native process engines and
  external bindings are explicit selections. No silent fallback is permitted.
- Policy TCP/Unix transport is independent of OCI/SIF/native process execution.
- Existing benchmark renderer profiles remain benchmark configuration; execution
  placement is a separate OVLAB-owned configuration section.
- Module image composition and offline replay remain exact-artifact operations.
  Batch roles share the neutral managed-job lifecycle. Image composition remains
  an explicit build-host operation. Qualification for a particular engine and
  platform is recorded separately from adapter availability.

## Selecting a policy engine

Leave `deployment.execution` absent to preserve the managed Docker/Unix flow.
In an experiment override, select an engine explicitly for the logical role:

```yaml
deployment:
  execution:
    policy:
      engine: external
      endpoint:
        transport: tcp
        host: 127.0.0.1
        port: 8123
    benchmark:
      engine: docker
```

Start an external policy separately with `ovlab deploy serve DEPLOYMENT_CONFIG
--host 127.0.0.1 --port 8123 --persistent`. Select the same policy, resource
registry, checkpoint and quantization in the service and evaluation configs.
Then use the ordinary `ovlab eval run EXPERIMENT_CONFIG` command. The external
process can run on the host or in a separately managed container. OVLAB checks
readiness and the peer's portable configuration/checkpoint/source identity,
then negotiates the ordinary policy/benchmark capability contract before any
prediction. A mismatched or older peer fails explicitly. OVLAB disconnects its
client without sending a service shutdown request.

For an OVLAB-managed Apptainer policy, use the same endpoint plus:

```yaml
deployment:
  execution:
    policy:
      engine: apptainer
      artifact: /absolute/path/policy.sif
      sha256: REPLACE_WITH_64_CHARACTER_SIF_SHA256
      # Optional absolute executable path; otherwise use apptainer from PATH.
      # executable: /opt/apptainer/bin/apptainer
      endpoint:
        transport: tcp
        host: 127.0.0.1
        port: 8123
```

Build the model's OCI image through `ovlab plugin build --config ...`. Convert it
with `apptainer build policy.sif docker-daemon:IMAGE:TAG`, then obtain its own hash
using `sha256sum policy.sif`. SIF production/conversion is currently an explicit
artifact preparation step, not an implicit runtime download. OVLAB verifies the
SIF before launch and after cleanup, and requires its embedded role, plugin-build
identity and RPC contract to match the selected registration. OCI-to-SIF
conversion preserves these labels. It mounts the frozen config bundle,
verified checkpoint and declared plugin resources, starts `ovlab deploy serve`
inside the SIF, waits for readiness, runs the benchmark and terminates only its
own process group. An occupied managed endpoint is an error. Persistent external
services and host network listeners must be reachable from the Docker daemon's
host; remote Docker daemons are not qualified by the local-host recipe.

TCP placement uses host networking explicitly. Its provenance must not claim
`network-none`; offline artifact resolution does not mean network isolation.
If either plugin requires network isolation, TCP placement fails rather than
weakening that requirement. External engines cannot enforce a read-only root or
mount contracts on someone else's process. Their GPU execution is the service
operator's responsibility; its model identity/capabilities are checked over RPC,
not attested by remotely inspecting hardware. TCP currently has no authentication
or encryption; use loopback or a trusted tunnel, not an exposed public listener.

The qualified role matrix is intentionally explicit:

| Role | Docker | External | Apptainer |
| --- | --- | --- | --- |
| Evaluation policy | Managed Unix or TCP | Persistent TCP endpoint | Managed pinned SIF, TCP |
| Evaluation benchmark | Compose or independent job | Unsupported | Independent prepared SIF job |
| Training and finalization | Independent job | Unsupported | Prepared SIF job |
| Report generation and metric replay | Independent job | Unsupported | Exact prepared module SIF |
| Image/module composition | Explicit build host | Unsupported | Explicit OCI-to-SIF conversion |

A benchmark's renderer `execution_profile` is independent of this engine binding.
A policy engine selection never changes the selected model, quantization,
adapter or benchmark. Those remain plugin-owned scientific settings.

## Plugin requirements

`ovlab-execution-sdk` supplies immutable `RuntimeRequirements`, `RuntimeMount`,
`Endpoint`, `Artifact` and `LaunchRequest` contracts without model, NumPy or
container dependencies. A policy implements `PolicyPlugin.execution_requirements`
and a benchmark implements `BenchmarkPlugin.execution_requirements` to return
its requirements. Neither hook selects an engine or emits Compose configuration:

```python
from ovlab_execution_sdk import RuntimeRequirements

# Inside the policy plugin class:
def execution_requirements(self, doc, repository_root, environment):
    return RuntimeRequirements(gpu=True, read_only_root=True,
                               transports=("unix", "tcp"))
```

Returning `None` uses the single compatibility projection from the existing
plugin manifest/runtime hooks. Registered source pins do not need to be rewritten
just to adopt the engine boundary. Requirements include GPU availability,
network isolation, read-only root, supported transports, literal environment and
absolute mounts with optional required files. Core config/checkpoint/module
locations and endpoint/provenance controls are reserved. Unsupported requirements
fail before workload launch, with no silent engine fallback. Engine compilers use
literal argv and explicit mounts; Apptainer also disables shell evaluation of
injected environment values and implicit host/CWD/admin bind mounts.

## Qualification — 2026-12-02

An isolated checkout and independent CPU example policy/benchmark qualified all
four policy placements through `ovlab eval run`, including standard metric and
HTML report modules. User model images, datasets, weights and historical runs
were not used or changed. Unique qualification image tags kept the existing
runtime tags intact. Apptainer 1.5.5 was installed unprivileged under `/tmp`.

| Policy placement | Canonical run suffix | Evaluation/report |
| --- | --- | --- |
| Docker, Unix socket | `15-44-14_a6b0375c` | Completed |
| Docker, TCP | `15-45-00_fc040415` | Completed |
| External native persistent TCP | `15-57-16_5ff1e58a` | Completed |
| Managed Apptainer SIF, TCP | `15-56-20_9fc9bd61` | Completed |

All run IDs begin `cpu-plugin-example_2026-12-02_`. Each contains three short
CPU episodes. All four canonical runs and reports passed verification. Metric
recomputation for the Apptainer run agreed with every recorded result
(`all_results_agree: true`). All placements share scientific hash
`f19e93fd9e63742f0a333a888c2e9776ec976348d539f3c96e3192dbe44fd701`,
while their four execution hashes differ.

The qualified SIF's own SHA-256 was
`7db0031db3901b8828a0437a0737d4d6ff6145296a55403dc69368ff81d6ec13`.
It was converted from the qualified CPU policy image built against framework
commit `3eab480`. Its inherited plugin build/role/contract labels were checked by
the updated coordinator. The final external and Apptainer benchmark worker used
framework commit `3f4a684`; the reporting base used `3eab480`. These independently
identified artifacts exercised the compatible SDK and RPC boundary across
framework builds; the image and SIF hashes are not interchangeable.

A valid alternate checkpoint selection was rejected during peer initialization,
before prediction or canonical-run creation. The external service remained
ready after both successful evaluation and rejected evaluation. Only the test
owner subsequently terminated it, with exit code 0. Managed Docker/TCP and
Apptainer services also shut down cleanly. Busy endpoints, changed SIF content,
wrong SIF build metadata, unsupported requirements, literal argv/environment,
process cleanup on benchmark failure, and frozen installed-worker operation
received focused regression coverage. The combined SDK/RPC/runner/service suite
passed 68 checks; final focused checks cover readiness and reserved environment
controls and CLI quantization overrides as well. The Docker orchestration
suite's 40 existing checks passed.

Receipts, canonical runs and verification output were retained under
`/tmp/ovlab-execution-qualification`; temporary runtime installations, checkout,
SIF and task-owned base-image tags are removed during cleanup. Module artifact
images and their referenced base images are kept for report replay; base images
use immutable `ovlab-module-base:<digest>` cache tags. This is CPU qualification:
Apptainer GPU execution, SingularityCE-specific behavior, remote Docker daemons
and cluster schedulers require their own qualification. Production images must
be rebuilt to include the new execution SDK and TCP identity fields.

For upstream engine semantics, see Apptainer's
[environment and `--no-eval` documentation](https://apptainer.org/docs/user/1.5/environment_and_metadata.html)
and [OCI conversion guide](https://apptainer.org/docs/user/1.5/docker_and_oci.html).

## GPU qualification — 2026-12-03

The production images were rebuilt and the three-step QuIC training → finalized
adapter → LIBERO evaluation → reporting workflow passed on an RTX 4090. The same
adapter was then evaluated with a policy in Apptainer and a benchmark in Docker.
The controlled comparison (`12-20-11_8a40573a`) preserves scientific hash
`6489885898dd317c107c3d689633153ce3db21607dc1954f9b975d4d3b172731`
and changes the execution hash. Canonical verification and independent metric
recomputation were also exercised for the GPU SIF run.

WSL2 GPU execution needs `--nv --nvccli` and explicit `NVIDIA_VISIBLE_DEVICES`.
The backend supplies these without model-specific instructions. This path
requires a private writable root overlay; a plugin requiring a read-only root
is rejected before launch. The SIF and input mounts remain immutable, and the
actual root mode is included in execution provenance. Standard Linux `--nv`
execution retains its existing read-only SIF behavior. See the upstream
[WSL GPU requirements](https://apptainer.org/docs/admin/1.5/installation.html#windows).


## Independent jobs and prepared execution

Set `deployment.backend: engines` to run a policy service and benchmark batch
job independently of Compose. Select a TCP endpoint explicitly. The coordinator
checks requirements, frozen plugin/module identities, checkpoint and readiness,
then launches the benchmark and a separate report job. It stops only its own
service. Docker and Apptainer use the same `LaunchRequest` and ownership rules;
externally owned policy endpoints are never stopped.

For an Apptainer-only evaluation host, select:

```yaml
deployment:
  backend: engines
  execution:
    policy:
      engine: apptainer
      endpoint: {transport: tcp, host: 127.0.0.1, port: 8123}
    benchmark:
      engine: apptainer
```

On the build host, build the selected plugin images first. Select the local
profile and resource bindings just as for a normal evaluation, then prepare:

```bash
ovlab deploy prepare --config configs/evaluation/my-eval.yaml \
  --output /scratch/ovlab-prepared --executable apptainer --json
```

This selects the exact native, metric-evaluation, metric-recompute and report
images. It exports immutable OCI IDs, converts SIFs once into a content-addressed
cache, verifies inherited build/module labels and hashes, and freezes the selected
configuration/control-source closure. The returned bundle SHA-256 pins that
closure and a separately pinned image catalog. Preparation never downloads
weights or datasets implicitly. `--dry-run` describes the configuration closure
without starting an engine or writing artifacts.

Copy the prepared directory to the execution host, install OVLAB and Apptainer,
and run:

```bash
ovlab deploy execute /scratch/ovlab-prepared --sha256 BUNDLE_SHA256 \
  --local-profile /scratch/my-machine.yaml \
  --data-root /scratch/ovlab-data \
  --runs-root /scratch/ovlab-data/runs \
  --exports-root /scratch/ovlab-data/exports --json
```

The local profile supplies checkpoint/dataset/static resource locations; large
weights are binds rather than Git or bundle contents. The same paths can be used
without overrides when the build and execution hosts share storage. Execution
verifies controls, catalog, SIF bytes and module labels before starting workloads.
It neither calls Docker nor builds/pulls missing images; missing or changed
artifacts require explicit preparation on the build host. Source registries,
plugin checkouts and `external/` are unnecessary on the execution host.

For individual worker preparation, repeat `--image IMAGE` instead of `--config`.
The resulting `execution-artifacts.json` and returned SHA-256 can be selected
with `OVLAB_EXECUTION_ARTIFACTS` and `OVLAB_EXECUTION_ARTIFACTS_SHA256`. This form
keeps ordinary explicit host configuration/profile selection and defaults batch
jobs to Apptainer. An explicit role binding still takes precedence. The
experiment-aware portable command currently packages evaluation controls;
training/workflow authoring profiles use the host configuration path with this
same prepared artifact catalog.

Runtime receipts under `exports/execution/` (or the training node's execution
export directory) record owned jobs, exact artifacts, input/output mounts,
GPU selection, networking and exit status. These derived receipts never modify
canonical runs. Engine provenance contributes to the execution hash and is
excluded from the scientific hash. TCP evaluation uses explicit host networking. Offline batch jobs request a
private `--net --network none` namespace; the backend checks host support before
launch and rejects unavailable isolation without falling back to host networking. CPU SIF roots are
read-only; WSL GPU jobs require the private writable overlay described above.
A local Apptainer request does not submit a cluster scheduler job.


The `none` network is supported for unprivileged users according to the
[Apptainer networking guide](https://apptainer.org/docs/user/1.5/networking.html).
An actual local probe confirmed that only loopback is visible. Hosts which
restrict unprivileged user/network namespaces will reject these batch requests.

## Independent-job qualification — 2026-12-03

The shared training/finalizer adapter completed another actual three-step QuIC
GPU workflow: `execution-backend-gpu-smoke_2026-12-03_13-04-06_fc4be93254`,
checkpoint `checkpoint-d3bd948380420ff78a3d6746e1395293`, and LIBERO evaluation
`execution-backend-gpu-smoke-eval_2026-12-03_13-07-35_756b6deb`, including reports.
This verifies the new Docker job lifecycle, separately from the earlier baseline.

The portable evaluation packet completed as
`cpu-plugin-example_2026-12-03_13-11-11_509d8c1b`: policy, composed metric benchmark
and report workers all ran as SIFs, with Docker replaced by a failing/logging
guard. The guard recorded no calls. Scientific hash remained
`ecde63594d53b4bfac483287b0cf2bca1621e7bc90f0c7e30f178c689dc7584b`, identical
to the independent Docker run `12-40-23_ef3d441d`. The packet contained frozen
controls and source locks; the execution command selected its own root and
registry rather than the development checkout. The report and metric code stayed
bound to their exact composed image/module identities. Evidence lives under
`/tmp/ovlab-execution-followup-20261203`.

`--compression gzip` is the portable default for new SIFs. Use
`--compression zstd` for faster preparation when the target Apptainer/SquashFS
installation supports it. A verified cached SIF keeps its original bytes and
hash even when a different compression preference is requested later.
Portable `--config` preparation requires catalog-managed SIFs: omit absolute
`artifact`/`sha256` bindings from the role config. Ordinary host evaluation still
supports those explicit bindings; they are outside a relocatable packet.

## SIF training qualification — 2026-12-03

The real CUDA training run
`execution-backend-gpu-smoke-train_2026-12-03_14-38-19_b0a89949` completed three
optimizer steps, finalization to `checkpoint-87e4697543073810041eb0e28cd8027a`
and its HTML performance report. All three job receipts record Apptainer, exit
code 0 and network `none`. The Docker invocation guard recorded zero calls.
Canonical training verification checked 27 files; checkpoint verification checked
10. Source OCI references had been superseded by production rebuilds; the prepared
SIF catalog remained sufficient for execution.

An additional native LIBERO SIF probe created an actual EGL context. On this
WSL host its renderer is Mesa/llvmpipe; CUDA training/inference uses the RTX 4090.
This qualification does not claim accelerated NVIDIA OpenGL rendering on WSL.


## Full SIF chain qualification — 2026-12-04

Checkpoint `checkpoint-87e4697543073810041eb0e28cd8027a` from the SIF training
above completed evaluation as
`execution-backend-gpu-smoke-eval_2026-12-04_10-22-35_42abab0a`. Policy, LIBERO
with the selected metric artifact, and reporting all ran in Apptainer. Every
owned eval job exited 0; canonical/report verification and independent metric
recomputation passed, with zero Docker guard calls. The short episode reached
its configured time limit.

The policy service retains the benchmark's observation interface and method
claims while stripping host placement fields. A regression verifies a 192×320
camera configuration across host and frozen service resolution. This prevents
model defaults from replacing the peer's actual interface.

Large qualification scratch was removed after verification; canonical evidence,
reports, trained checkpoints and frozen receipts remain under
`/tmp/ovlab-execution-followup-20261203`. See the
[phase outcome](EXECUTION_BACKEND_PHASES.md) and
[Karolina/Leonardo notes](HPC_EXECUTION.md) for deployment boundaries and the
next scheduler qualification gates.

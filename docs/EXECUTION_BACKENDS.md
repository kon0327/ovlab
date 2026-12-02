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
  Supporting a policy engine does not imply supporting that engine for training,
  report generation, metric image composition or replay; unsupported roles must
  be rejected explicitly until their adapters are qualified.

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
| Evaluation benchmark | Managed | Unsupported | Unsupported |
| Training, reports, metric composition/replay | Existing Docker owners | Unsupported | Unsupported |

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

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

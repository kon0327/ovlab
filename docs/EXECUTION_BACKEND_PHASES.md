# Execution backend follow-up

The accepted outcome is a GPU-qualified policy boundary, engine-independent
benchmark execution, shared batch execution for training/metrics/reporting, and
explicit portable OCI/SIF preparation. Build-time Docker availability must not
become a runtime requirement on an Apptainer-only host.

## Audited implementation sequence

1. Rebuild production images, qualify three optimizer steps → finalized
   checkpoint → LIBERO evaluation → reports. Qualify GPU policy execution in
   Apptainer. Preserve user jobs, weights and previous run artifacts.
2. Add a managed job lifecycle shared by Docker/Apptainer. Add an evaluation
   coordinator which launches policy then benchmark and performs compatibility,
   output and cleanup checks without Compose. Require explicit TCP links for
   independent engines; reject incompatible network guarantees before launch.
3. Adapt training, finalization, report generation and metric replay to the same
   resolved job contract. Keep canonical inputs read-only and preserve their
   artifact locks. An execution engine cannot substitute different module code.
4. Add explicit content-addressed SIF preparation and portable execution bundles.
   Verify source image/module labels, SIF hash, config/checkpoint bindings and
   output locations independently. Run a fully prepared pipeline without Docker
   access and test missing/tampered artifacts before workload startup.

## Audit findings and gates

- A benchmark SIF must be converted from the **composed metric evaluation image**,
  not only the native benchmark image. Its module artifact/build/base labels must
  match the frozen metric execution lock.
- Reporting/replay must use their exact recorded module artifacts. Preparation
  may use Docker on a build host; execution must consume immutable artifacts and
  never silently rebuild or pull them.
- Existing Compose behavior stays available while a separate coordinator owns
  direct-engine lifecycle. Runtime launch descriptions must not depend on a
  particular model name or Compose interpolation.
- Scientific hashes exclude placement. Execution receipts record engine,
  artifact identity, endpoint ownership, effective requirements and exit status.
- Cleanup targets only resources started by the coordinator. External services
  are probed/connected but never terminated.
- Phase completion requires focused tests, a second review, a real smoke where
  the host supports it, a commit, and removal of task-owned temporary resources.
- GPU checks use currently available capacity and never terminate unrelated jobs.
  CPU examples verify integration separately from real model qualification.

## Qualified local outcome — 2026-12-04

| Phase | Result and evidence |
| --- | --- |
| GPU baseline | Production training → checkpoint → LIBERO evaluation/report passed; controlled Docker versus SIF policy comparison retained scientific hash `6489885898dd317c107c3d689633153ce3db21607dc1954f9b975d4d3b172731`. |
| Independent evaluation | Docker jobs and prepared SIF policy/metric-benchmark/report jobs passed without Compose. A relocated CPU packet ran from an archived core-only installation, without plugin checkouts or `external/`. |
| Shared batch execution | Actual CUDA training, finalization and reporting ran as SIF jobs in network `none`, with Docker blocked. The finalized checkpoint then completed LIBERO evaluation and reporting with all workers in Apptainer. |
| Explicit preparation | OCI/module labels, independent SIF/catalog/control pins, cache reuse, required resource binds and pre-start rejection of missing/tampered artifacts were checked. No implicit Docker/build fallback occurred. |

Final SIF chain:

- Training: `execution-backend-gpu-smoke-train_2026-12-03_14-38-19_b0a89949`.
- Checkpoint: `checkpoint-87e4697543073810041eb0e28cd8027a`.
- Evaluation: `execution-backend-gpu-smoke-eval_2026-12-04_10-22-35_42abab0a`.
- Compatibility, policy, benchmark and report job receipts all record Apptainer
  and exit code 0. Canonical verification, report verification and independent
  metric recomputation passed (`all_results_agree: true`). Docker guard: zero calls.

The final real smoke exposed a peer-context bug: an isolated policy service used
its default camera shape instead of the selected benchmark shape. The coordinator
now freezes the complete declarative peer context and removes host placement
fields. It starts no benchmark in the policy service. A regression with 192×320
images verifies shape, method claims and unchanged scientific identity.

Validation includes the 323-check CLI/module regression, 41 final resolver/peer
checks, preparation/integrity checks and actual CPU/GPU pipelines. All ten
production roles were rebuilt with worker revision `774bc40`. Later fixes concern
host coordination/preparation; the final host was exercised against these workers
and the earlier compatible policy/training SIFs. Runtime provenance preserves each
artifact's own identity rather than pretending the framework revisions are equal.

The one short LIBERO episode ended at the configured time limit. This qualifies
execution and checkpoint handoff; it is not an accuracy study. On this WSL host,
CUDA uses RTX 4090 while EGL uses Mesa/llvmpipe.

## Retained evidence and cleanup

`/tmp/ovlab-execution-followup-20261203/QUALIFICATION.json` indexes the final
qualification. Canonical runs, trained checkpoints, reports, module artifacts,
logs and frozen config/catalog receipts remain. Temporary SIFs, runtime tools,
core-only checkout, copied input datasets/weights and ignored test configs were
removed (about 73 GB of scratch reduced to 53 MB of evidence). Post-cleanup
training, evaluation and checkpoint integrity checks passed. Production images,
replay module images, available immutable module bases and the original two
stopped containers/volume remain. Original user datasets/weights were not modified.

## Scope of the next phase

Portable `--config` packets currently freeze evaluation controls. Training and
workflow authoring use the same prepared SIF catalog with their host configuration
closure. Slurm submission, site-specific GPU visibility/runtime negotiation,
multi-node services and cluster qualification remain separate work; see
[Karolina/Leonardo deployment notes](HPC_EXECUTION.md). No cluster-ready preset or
Singularity PRO qualification is implied by these local Apptainer tests.

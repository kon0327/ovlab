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

## Progress

- Production baseline: all registered images rebuilt successfully. GPU workflow
  `execution-backend-gpu-smoke_2026-12-03_11-55-10_fc4be962cb` completed:
  three optimizer steps, four changed adapter tensors, finalized checkpoint
  `checkpoint-e1147039ec0c242fdd806c8fdb32f0cb`, LIBERO evaluation
  `execution-backend-gpu-smoke-eval_2026-12-03_11-59-29_10c67a63`, and reports.
  Workflow and checkpoint integrity verification passed. Evidence is retained in
  `/tmp/ovlab-execution-followup-20261203`.
- Shared lifecycle foundation: neutral requests carry scratch memory, groups,
  selected GPU, interactive output and execution ownership. Managed jobs drain
  captured output, reap their process groups, and verify Docker ownership before
  stopping/removing containers. A missing daemon cannot masquerade as successful
  cleanup. Initial lifecycle/engine/endpoint regression: 25 checks passed.
- Apptainer GPU qualification and the independent evaluation coordinator are in
  progress; their qualification is not implied by the Docker baseline.

- GPU Apptainer policy evaluation completed with the same finalized adapter:
  `execution-backend-gpu-smoke-eval_2026-12-03_12-13-41_90adce0b`. On WSL2,
  the backend uses `--nv --nvccli` and explicit NVIDIA device binding. The
  required private writable overlay is recorded; read-only-root requirements
  are rejected instead of silently weakened. CUDA and actual QuIC/LIBERO
  inference/report generation passed. Artifact/engine/installed-worker review:
  31 checks passed. Benchmark execution without Compose remains the next gate.

  A controlled comparison using the identical frozen protocol and checkpoint
  file manifest completed as `12-20-11_8a40573a`: scientific hash remains
  `6489885898dd317c107c3d689633153ce3db21607dc1954f9b975d4d3b172731`;
  execution hashes differ. The earlier preliminary SIF test used a different
  protocol requirement, so it is not the placement identity comparison.

- Independent engine coordinator: real CPU run
  `cpu-plugin-example_2026-12-03_12-40-23_ef3d441d` completed policy startup,
  benchmark evaluation with frozen metric modules, shutdown and report/export
  publication without Compose. The policy-only service configuration is included
  in the verified config bundle. Source inputs stay read-only and operational
  receipts live outside canonical runs. Report adapter regression: 34 checks;
  focused service-bundle/engine regression: 23 checks. SIF qualification of this
  full path is still in progress.

- Shared Docker training/finalizer/report jobs passed a second real GPU workflow
  (`13-04-06_fc4be93254`), finalized checkpoint and LIBERO evaluation/report.
  Prepared CPU SIF policy → metric benchmark → report completed as
  `13-11-11_509d8c1b` with Docker disabled by an invocation guard (zero calls),
  preserving the independent Docker run's scientific hash. Portable controls,
  native/composed images and module artifacts have separate integrity pins.
  Resolver/preparation checks: 44 passed; adapter/isolation checks: 49 passed.
  Batch network-none support was independently probed and now preserves required
  training/report isolation, with explicit rejection on incapable hosts.

- Second review: independent planning no longer requires a Compose `.env` file;
  configured GPU binding and optional W&B tracking are retained. The training
  execution-plan identity includes engine, image/SIF, catalog, GPU and networking.
  Public CLI/resolver review passed 216 checks; targeted placement/training
  checks passed 40. A relocated packet ran from an archived core-only installation
  with explicit replacement resource/output paths and no plugin checkout or
  `external/`: `cpu-plugin-example_2026-12-03_13-17-32_ca02e097`. Docker remained
  disabled. SIF metric replay agreed with every recorded result.

- Production rebuild on worker revision `774bc40` completed all ten registered
  roles. The final wider regression passed 323 checks. Actual SIF training,
  finalization and reporting completed with Docker blocked:
  `execution-backend-gpu-smoke-train_2026-12-03_14-38-19_b0a89949`, checkpoint
  `checkpoint-87e4697543073810041eb0e28cd8027a`. All three jobs exited 0 in network
  namespaces (`none`); canonical/checkpoint integrity verification passed.
  Final preparation/portability regression passed 26 checks. The remaining
  runtime gate is LIBERO evaluation of that checkpoint with the benchmark also
  in Apptainer. WSL's EGL probe uses Mesa/llvmpipe rather than NVIDIA OpenGL.

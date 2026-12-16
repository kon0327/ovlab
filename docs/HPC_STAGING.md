# Node-local staging for HPC jobs

Keep `OVLAB_DATA_ROOT`, `OVLAB_RUNS_ROOT`, `OVLAB_EXPORTS_ROOT`, checkpoints,
leases and the Slurm chain on shared storage. A node may disappear between
segments. Only disposable inputs belong on its local disk.

## Managed SIFs

For a cluster providing a private, job-scoped local `SLURM_TMPDIR` or
`TMPDIR`, export this setting before `./ovlab slurm submit` or inside the
batch job before running OVLAB.

```bash
export OVLAB_SIF_CACHE=job
```

The compute process selects `SLURM_TMPDIR` first and falls back to
`TMPDIR`. It creates `ovlab-sif-<uid>-<SLURM_JOB_ID>` there. Verify the
site actually supplies local scratch and cleans it at job end. For other
sites, set `OVLAB_SIF_CACHE` to an absolute, private directory on the
node with an existing parent. Use a user-owned mode 0700 directory
without symlinks or overlap with writable container mounts. Shared
writable ancestors must have the sticky bit set. OVLAB leaves
the cache in place for reuse. Budget local disk space for each distinct
SIF, including new copies if source files change. Unset the variable to
keep the original shared-file behavior.

The setting affects managed Apptainer and Singularity jobs and
`ExecutionEngines.run`. Catalog inspection still checks the original
source. Docker, external services and separate site launchers continue
using their existing paths.

* On a cold launch one process copies a SIF while checking its SHA-256.
  A file lock serializes publication. Other jobs can use the copy once
  published. The local filesystem must support POSIX locks and hard links.
* The key includes the pinned SHA-256 and source device, inode, size,
  modification time and change time. OVLAB checks that the original file
  remains available and unchanged through the launch. Each invocation
  verifies the local bytes before and after execution. A corrupt entry
  or a staging error stops the launch. Select a fresh private cache to
  recover from a damaged entry.
* Managed job receipts preserve the submitted artifact and record the
  actual SIF path in `artifact_runtime.path`. The transient path does
  not enter `OVLAB_EXECUTION_BACKEND` or change the experiment identity.

The local concurrency test in [test_sif_staging.py](../code/tests/unit/test_sif_staging.py)
checks that eight overlapping launches open one shared source once for
staging. It uses an inert fixture. Actual speed depends on the node's
disk, the SIF sizes and how often the job reuses each image.

## Optional host CLI snapshot for a single allocation

For sites where importing hundreds of Python files is slow, use an
immutable, clean checkout and a private archive of the host packages.
The following example keeps normal package directories, `__file__`
and plugin resources. It leaves the experiment root and paths to plugins,
configuration and results on the shared filesystem. It applies to a
single batch allocation. Keep using the shared checkout for automatic
Slurm chains so a successor never inherits stale local paths.

Prepare once from the shared checkout. Set `PACKET_PARENT` to a private
shared directory. Pass the exported variables through the scheduler.

```bash
set -euo pipefail
export OVLAB_ROOT="$(pwd -P)"
export CLI_REVISION="$(git rev-parse HEAD)"
test -z "$(git status --porcelain -- code/apps code/packages)"
packet=$(mktemp -d "${PACKET_PARENT:?}/ovlab-cli.XXXXXXXX")
export CLI_ARCHIVE="$packet/cli.tar"
git archive --format=tar "$CLI_REVISION" 'code/packages/*/src/*' 'code/apps/*/src/*' > "$CLI_ARCHIVE"
export CLI_SHA256="$(sha256sum "$CLI_ARCHIVE" | cut -d' ' -f1)"
```

Run the following inside the allocation with the host Python environment
already activated and local scratch mounted executable. The wrapper
keeps the staged packages first for recursive CLI calls. Use a fresh
scratch directory for each allocation. The sample invokes only CLI help.

```bash
set -euo pipefail
cd "$OVLAB_ROOT"
test "$(git rev-parse HEAD)" = "$CLI_REVISION"
export OVLAB_NODE_CLI="$(mktemp -d "${SLURM_TMPDIR:?}/ovlab-cli.XXXXXXXX")"
export OVLAB_NODE_PYTHON="$(command -v python3)"
cp "$CLI_ARCHIVE" "$OVLAB_NODE_CLI/cli.tar"
printf '%s  %s\n' "$CLI_SHA256" "$OVLAB_NODE_CLI/cli.tar" | sha256sum --check
tar --extract --file "$OVLAB_NODE_CLI/cli.tar" --directory "$OVLAB_NODE_CLI"
export OVLAB_PYTHON="$OVLAB_NODE_CLI/host-python"
cat > "$OVLAB_PYTHON" <<'PYTHON_WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
paths=("$OVLAB_NODE_CLI"/code/{packages,apps}/*/src)
(( ${#paths[@]} > 0 ))
prefix="$(IFS=:; echo "${paths[*]}")"
export PYTHONPATH="$prefix${PYTHONPATH:+:$PYTHONPATH}"
exec "$OVLAB_NODE_PYTHON" "$@"
PYTHON_WRAPPER
chmod 700 "$OVLAB_PYTHON"
"$OVLAB_ROOT/ovlab" --help
```

Keep the archive hash and revision with the job log. Use archives
created by the trusted checkout. Rebuild the archive after changing
the host CLI. This example does not stage external dependencies, model
weights or source mounts inside custom containers.

## Leonardo Booster I/O measurements, 2026-12-16

The [raw timings](measurements/leonardo-io-20261216.csv) use wall seconds.
Each comparison used a single node with four CPU cores, Python 3.11.7
and SingularityPRO 4.3.1. No GPU, policy service, simulator or new episode
was involved. The first call used the caches as found. No OS or shared
filesystem cache was flushed.

### Temporary units and final output

Job `91334` on `lrdn0051` used the four saved LIBERO units from
[jobs 87134 and 87565](HPC_EXECUTION.md#two-openvla-services-and-two-libero-workers).
The plan SHA-256 was
`c2ffc14b1e528e83d646172c7a21a294f90027e04c1b0733fb8a2d5972186c7e`.
Each process prepared the same traces in memory before timing. Each trial
used a fresh directory on Lustre scratch. One trial published all four
units with synchronization, verified their inventories and read the traces
through the store API. The read includes its own integrity checks.
The three variants rotated through first, second and third place.

The table uses the six complete rounds (zero-based `seq` 0–5).
Each column reports its own median in seconds. The range is for total
elapsed time. All timings exclude queue wait.

| Revision | Mode | Files | Publish | Verify | Read | Total | Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `83de8d0` | `old` | 316 | 69.209 | 0.363 | 0.565 | 70.139 | 39.416–90.836 |
| `330b393` | `files` | 316 | 55.450 | 0.368 | 0.498 | 56.328 | 21.389–128.122 |
| `330b393` | `packed` | 8 | 0.218 | 0.015 | 0.063 | 0.299 | 0.179–3.369 |

Packed units were faster in all six rounds. Ratios of the total medians
were 234× against the previous revision and 188× against separate files on
the same revision. Most of the savings came from publishing fewer files.
These ratios apply only to the temporary unit operations for this fixture.
They exclude the final run, host startup, model loading and inference.

In the first three rounds, each new format also went through offline
assembly into the unchanged canonical layout on Lustre. The timers excluded
the subsequent run audit and byte comparison. All six audits verified four
episodes and all 304 NPY payloads matched the saved outputs byte for byte.
Assembly alone took 10.15 s (3.78–22.65 s) for files and 15.85 s
(12.29–17.94 s) for packed input, reported as median (range). This small
sample shows no reliable speedup in publication. The canonical writer still
creates individual files. The earlier job 87565 also launched models and
used a different environment, so its elapsed time is unsuitable as a
baseline for this step.

### Host imports

In job `91334`, each measurement started a fresh Python process and imported
`OvlabApplication` and `ExperimentRunner` from revision `330b393`.
NumPy was local in both conditions. Python bytecode writes were disabled.
The first shared import took 1.830 s, followed by 0.451 s from local tmpfs.
Unpacking the archive of both revisions took 0.160 s once. The four later
pairs had medians of 0.482 s and 0.452 s. The first pair also warmed common
dependencies. This comparison covers host imports with pre-staged code,
excluding interpreter module setup, plugin resolution and model loading.

### Managed SIF startup

Each trial used OVLAB `330b393` to launch a Python print command with
`run_job` inside the same 4,370,903,040-byte LIBERO image
(`ab810e445ef84a48353cf993b113a800ce5673742bf4d26f7c90df08425a5d80`).
The shared path was on WORK. The `OVLAB_SIF_CACHE=job` path used a
private directory on the node's 10 GiB tmpfs. Startup timings include
verification of the image bytes before and after the command. The first
shared launch preceded the first copy, then the order alternated.
Each launch checked the output, exit code and actual SIF path in the receipt.

| Job and node | First shared / staged (s) | Later median shared / staged (s) | Time saved on later calls | Four launches shared / staged (s) |
| --- | ---: | ---: | ---: | ---: |
| `91334` on `lrdn0051` | 15.793 / 15.990 | 15.886 / 8.350 | 47.4% | 62.754 / 41.082 |
| `91388` on `lrdn0005` | 12.971 / 13.967 | 9.042 / 8.338 | 7.8% | 40.048 / 39.104 |

Cumulative time with staging first fell below shared time on launch two
and three respectively. Both jobs completed with exit code zero. For
repeated launches of the same image, consider staging if local capacity
permits. The benefit depended on shared read performance. For single-use
images the initial copy added cost in both tests. The CSV column
`process` measures the child process interval, excluding image checks.

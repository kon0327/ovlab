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

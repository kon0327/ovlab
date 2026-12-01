# Extension developer workflow

Model and benchmark plugins are independent projects. Metric and report modules
use the same registry/source mechanism and independent SDK contracts. A model
integration depends on OVLAB interfaces, never on a concrete benchmark package.
A report consumes recorded metric results, never a metric implementation.

## Acceptance stages

1. Qualify the authoring instructions with independent CPU policy and benchmark
   projects, using local registration and an immutable Git commit. Build images,
   evaluate, verify canonical artifacts, recompute metrics and verify reports.
2. Give every published integration CPU CI: build a wheel, validate its assets,
   manifest, configuration templates and every declared provider's control API.
   Check the support library separately. Native/GPU execution remains an explicit
   release gate; a control-only check cannot establish numerical compatibility.
3. Document version boundaries and qualify a reviewed, exact-commit registry
   update. Keep old experiments and frozen execution identities reproducible.
4. Publish one small optional external metric module and qualify local/Git
   selection, numerical expectations, replay and report consumption. Standard
   general-purpose metrics/reports stay in OVLAB.

Each stage requires a second review, appropriate tests and its own commit.
Qualification receipts retain commands, source/image identities and results;
remove owned temporary workspaces/containers, retain durable replay artifacts.

## Independent CPU projects

Prerequisites: the [OVLAB host environment](../ENVIRONMENT.md), Git and Docker
with BuildKit. Start from the policy and benchmark templates, each in a separate
project directory outside OVLAB. Their IDs intentionally stay `example-policy`
and `example-benchmark` while learning the contracts. Production projects need
unique project/provider/package/image names and their own dependency locks.

From the OVLAB checkout:

```bash
mkdir -p /tmp/my-ovlab-projects
cp -a examples/policy-plugin /tmp/my-ovlab-projects/policy
cp -a examples/benchmark-plugin /tmp/my-ovlab-projects/benchmark
python3 examples/benchmark-plugin/configure.py \
  --policy-project /tmp/my-ovlab-projects/policy \
  --benchmark-project /tmp/my-ovlab-projects/benchmark \
  --data-root /tmp/my-ovlab-data
source configs/local/cpu-plugin-example.sh
./ovlab plugin check example-policy
./ovlab plugin check example-benchmark
bash deploy/scripts/build-images.sh reporting
./ovlab plugin build --config configs/evaluation/cpu-plugin-example.yaml
./ovlab eval run configs/evaluation/cpu-plugin-example.yaml --offline --json
```

The generator refuses to overwrite user edits. Its shell file supplies the same
roots to host commands and containers; source it before build, evaluation and
replay. Use the evaluation's returned run path:

```bash
./ovlab eval verify RUN
./ovlab report recompute RUN
./ovlab report verify RUN
```

The generator creates explicit local registrations. To exercise registration
itself, copy the registry into a second ignored user file, remove only the two
example project entries, then register each directory with `plugin register
/path --registry configs/extensions/independent.json`. For Git, initialize and
commit each project, publish it (a `file://` bare repository also suffices for a
local transport test), and register with:

```bash
./ovlab plugin register REPOSITORY_URL --commit FULL_40_CHARACTER_COMMIT \
  --registry configs/extensions/independent.json
export OVLAB_EXTENSION_REGISTRY="$PWD/configs/extensions/independent.json"
./ovlab plugin check example-policy
./ovlab plugin check example-benchmark
./ovlab plugin build --config configs/evaluation/cpu-plugin-example.yaml
./ovlab eval run configs/evaluation/cpu-plugin-example.yaml --offline --json
```

Use a registry without a conflicting existing binding. `register` preserves
existing bindings; it does not silently replace a local project with a remote
one. The checkpoint remains an explicit resource independent of the source pin.
A full SHA selects code; moving branches/tags are never reproducibility pins.
No mutable `external/` directory is required. Git acquisition happens explicitly
at registration/build/sync, not in frozen runtime workers.

For implementation details use the [policy guide](POLICY_PLUGINS.md),
[extension architecture](EXTENSION_ARCHITECTURE.md) and [module guide](MODULES.md). Templates
are teaching fixtures; their documentation links refer back to this OVLAB
checkout. The Python distributions and Docker recipes must work without that
original template location.

## Qualification receipts

### Stage 1 — 2026-12-01

- Independent CPU projects copied outside OVLAB; both local registration and
  full-commit Git registration passed public CLI control checks and image builds.
- Local run: `cpu-plugin-example_2026-12-01_15-32-49_593ee3b8`; evaluation,
  canonical verification, exact metric recomputation and report verification passed.
- Git run: `cpu-plugin-example_2026-12-01_15-34-21_640add25`; evaluation,
  canonical verification, exact metric recomputation and report verification passed.
- Integration tests: seven passed; shared registration tests: eleven passed.
- Second review fixed implicit/default manifest equivalence in idempotent
  registration and checked shell quoting of paths containing spaces, quotes and
  literal dollar signs. No global registry or existing user configuration changed.
- Receipts and durable runs: `/tmp/ovlab-developer-20261201/`. Compose removed
  owned evaluation containers/volumes. Developer workspaces remain temporarily
  for the following module and CI stages and are removed after final replay.

## CPU CI for an independent project

`python deploy/scripts/check-extension-project.py /absolute/project` is the
common gate, run from a pinned OVLAB checkout. It builds in a temporary copy,
checks importable wheel modules, installs the wheel, deletes its build source,
and checks the installed manifest, declared configuration templates, every
provider control contract, Docker recipes and lock files. It acquires only
explicit control dependencies, never model weights or native upstream sources.
A library without a manifest uses repeated `--library-import MODULE` options.
All temporary build/cache files are removed even on failure.

Install `deploy/locks/extension-ci.requirements.txt` into a fresh Python 3.10
virtual environment first. These are CPU gate dependencies; they do not replace
plugin runtime locks. Project-specific tests run in addition to this shared
gate. The repository workflow also tests Git pinning and frozen SDK workers.

Each integration CI checks out its own candidate and a full OVLAB commit. The
SDK pin must be updated deliberately and checked before release; testing a
moving framework branch would conceal compatibility drift. Workflow actions
are pinned by full commit, credentials are not persisted, and jobs have read-only
contents permission, following [GitHub's workflow security guidance](https://docs.github.com/en/actions/reference/security/secure-use).
CPU CI reports `runtime_tested: false`; real native image and GPU qualification
remain separate release requirements. The registry continues to select the
previously GPU-qualified production commits until a candidate passes those gates.

### Stage 2 — 2026-12-01

- Fresh virtual environment contains only the pinned CPU gate dependencies;
  all five published projects passed wheel/control checks without Torch.
- Root CI integration gate: nine passed, including missing-wheel-asset rejection,
  CPU example composition, immutable Git selection and source-free workers.
- Second review found that teaching-template wheels omitted their project
  resources. All four templates now ship manifests/defaults/build assets;
  the wheel gate verifies the installed closure after deleting build sources.

The first hosted root gate exposed an undeclared dependency on the developer's
cached production plugins in the test bootstrap. The root CPU job now selects
its local CPU example registry explicitly; it starts without external sources
or plugin caches. Standalone integration jobs use their private installed-wheel
registries and passed the hosted gate independently.

The follow-up hosted run showed that the bootstrap script itself hardcoded the
production registry. It now honors the explicit `OVLAB_EXTENSION_REGISTRY`
override while retaining its normal registered-project default. A regression
checks that the CPU override produces only selected local control paths.

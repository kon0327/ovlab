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

## Version and compatibility boundaries

These identities answer different questions and must stay separate:

| Identity | Meaning | Compatibility check |
| --- | --- | --- |
| Project version | Independently released Python distribution | Wheel and manifest versions must match |
| Provider API | SDK control/runtime interface | Exact supported API, implementation and SDK contract |
| Config schema | Serialized configuration format | Schema plus semantic validation during composition |
| Metric method version | Scientific result semantics | Recorded exact method/config/unit; change when results change |
| Git commit | Exact integration/support implementation | Full immutable SHA, origin and clean source verified |
| Native/checkpoint revision | Upstream runtime or model weights | Separate manifest source or experiment resource identity |

Current public provider APIs are policy **2**, benchmark **1**, dataset **1**,
metric **1**, report **1**. Manifest `ovlab.extension/v1` and registry
`ovlab.extensions/v1` do not imply that these provider APIs share a version.
Unsupported APIs fail before runtime initialization. A plugin's version need
not match OVLAB's version. During the pre-1.0 SDK series, new integrations should
bound SDK dependencies to the qualified minor series (`>=0.2.0,<0.3`); templates
do so. A changed SDK minor requires explicit CI and runtime qualification.
The existing production integrations additionally pin exact source commits,
including the shared support library; package ranges alone never establish an
experiment's source identity. A native image must provide a dependency set that
satisfies these requirements; the CPU wheel gate uses explicit SDK source paths
and is not a native dependency solver.

## Reviewed Git pin updates

Keep qualification separate from changing the default registry. Copy the full
registry into an ignored candidate, then inspect the planned same-origin change:

```bash
cp plugins/registry.json configs/extensions/candidate.json
./ovlab plugin update openvla --registry configs/extensions/candidate.json \
  --expect-commit OLD_FULL_SHA --commit NEW_FULL_SHA --dry-run --json
./ovlab plugin update openvla --registry configs/extensions/candidate.json \
  --expect-commit OLD_FULL_SHA --commit NEW_FULL_SHA --json
```

`module update` uses the identical source mechanism. The explicit expected pin
prevents accidentally advancing a different selection. Apply acquires the exact
candidate and declared controls, validates project/category, all provider SDKs
and declared templates, then atomically publishes the registry file. Failure or
an observed competing registry edit preserves its contents. This is an
optimistic guard, not a lock against arbitrary external editors. Source caches
may be populated while validating; old pins/caches are retained. The source URL
and project ID stay fixed. Local development or changing repositories uses a
separate explicit registration instead.

Dry-run performs no fetch or registry/cache mutation and reports
`candidate_checked: false`. Applying reports `runtime_tested: false`; it validates
controls and templates, not native libraries, hardware or scientific outcomes.
Build the explicit experiment with the candidate registry, run its CPU/native
smoke as appropriate, verify canonical artifacts/replay/reports, and review the
old/new source plus any capability/config changes. Only then copy the reviewed
binding into the tracked default registry and commit that diff. Existing images
must be rebuilt for a changed source pin, even when the change is documentation.
CI-only commits in independent repositories do not force default pin promotion.

Rollback repeats `update` with old/new commits reversed in a private registry,
then reuses/rebuilds the corresponding qualified image. Historical runs retain
their frozen sources/configs and exact image identities; updating authoring
registration never rewrites those records. Retain the recorded images/artifacts
for exact offline replay.

### Stage 3 — 2026-12-01

The shared update implementation has positive and negative Git fixtures:
unsupported API, wrong category, invalid configuration, a stale expected pin,
nonmutating dry-run and a competing registry edit. The same operation serves
plugin/module CLI commands; registration remains conflict-preserving.

Second review: 69 related tests passed; the expanded root gate passed 36 tests
in the fresh CPU environment with an explicit local registry. Packaging checks
now distinguish `.data` resources from importable namespaces, and template
asset collection is explicit rather than recursively collecting arbitrary files.

Real CLI pin-update smoke passed planning/apply, rebuilt both affected CPU roles,
evaluated `cpu-plugin-example_2026-12-01_15-45-37_7d85e2ae`, verified canonical
integrity, recomputed metrics and verified the report. Old/new source pins and
full receipts are in `/tmp/ovlab-developer-20261201/update-smoke.json`.
The preceding hosted root gate also passed at `677b016`.

### Stage 4 review finding

The first real external-module image build rejected the newly packaged wheel
assets: the existing installer prohibited all `.data` entries. The correction
permits only the selected module's own `share/ovlab/extensions/PROJECT` resources,
binds each built wheel to its project, and records the resource inventory.
Dependency wheels retain the external-data prohibition; scripts, path hooks,
foreign project paths, existing base assets and symlink destinations are
rejected. Module artifact/runtime/SDK regression: 182 passed. Docker acceptance
is repeated against this corrected installer before completing this stage.

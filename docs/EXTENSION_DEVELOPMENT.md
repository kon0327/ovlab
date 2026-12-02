# Extension developer workflow

Model and benchmark plugins are independent projects. Metric and report modules
use the same registry/source mechanism and independent SDK contracts. A model
integration depends on OVLAB interfaces, never on a concrete benchmark package.
A report consumes recorded metric results, never a metric implementation.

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

The generator creates explicit local registrations. For Git, initialize and
commit each independent project and publish it. A `file://` bare repository also
suffices for a local transport test. Create a fresh private registry with the
same infrastructure/modules and no conflicting example bindings:

```bash
python3 - <<'PYTHON'
import json
from pathlib import Path
source = Path('configs/extensions/cpu-example.json')
document = json.loads(source.read_text())
for project in ('example-policy', 'example-benchmark'):
    del document['projects'][project]
with Path('configs/extensions/independent.json').open('x') as stream:
    json.dump(document, stream, indent=2)
PYTHON
./ovlab plugin register POLICY_REPOSITORY_URL --commit POLICY_FULL_SHA \
  --registry configs/extensions/independent.json
./ovlab plugin register BENCHMARK_REPOSITORY_URL --commit BENCHMARK_FULL_SHA \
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

## CPU CI for an independent project

`python deploy/scripts/check-extension-project.py /absolute/project` is the
common gate, run from a pinned OVLAB checkout. It builds in a temporary copy,
checks importable wheel modules, installs the wheel, deletes its build source,
and checks the installed manifest, declared configuration templates, every
provider control contract, Docker recipes and lock files. It acquires only
explicit control dependencies, never model weights or native upstream sources.
A library without a manifest uses repeated `--library-import MODULE` options.
All temporary build/cache files are removed even on failure. Cross-project
configuration examples need explicit companion fixtures, for example:

```bash
python deploy/scripts/check-extension-project.py examples/benchmark-plugin \
  --companion-project examples/policy-plugin
```

Companions are local projects (or separately checked-out pinned Git fixtures).
Only the primary project's installed wheel is under test; qualify each companion
independently as well. Controls are acquired only for those explicit projects.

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
mkdir -p configs/extensions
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
guard shared by registration and update writers, with a stable advisory lock
around publication. It detects observed content changes by external editors;
uncooperative external writes cannot participate in that lock. Source caches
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

## Optional external metric module

The [weighted trace length project](https://github.com/kon0327/ovlab-module-trace-length)
is an independent distribution with its own defaults, bounded SDK dependencies,
known-value tests and pinned CI. It uses no model or benchmark implementation.
Its Docker pipeline needs the packaged-resource installer introduced in framework
commit `4aa701795de9c327df7ccf22f8d59e8105d54528`, or a qualified release including
that fix. The module README and pinned CI state this requirement explicitly;
SDK package bounds alone do not identify features in an unreleased checkout.
Register it into your complete private registry:

```bash
./ovlab module register https://github.com/kon0327/ovlab-module-trace-length.git \
  --commit 1ef879af9e4a901a9d13fc7a952ffcfc48a2fce8 \
  --registry configs/extensions/independent.json
./ovlab module check trace-length --registry configs/extensions/independent.json
```

Select `module://trace-length/default.yaml` explicitly in a metric set, or extend
it in a local config to change `settings.multiplier`. The module README supplies
a complete CPU experiment example combining it with standard metrics and the
standard report. Large weights and native model sources remain separate inputs.
Generic metrics and reports remain bundled; the optional extension is not added
to the default registry. For another report implementation start with the
[report module template](../examples/module-extensions/report-example/README.md).

Module wheels may include their complete project under
`share/ovlab/extensions/PROJECT`. The image builder accepts only the selected
module's own resource prefix, rejects collisions/symlink destinations in the
base, and keeps dependency wheels from installing external data/scripts or path
hooks. Frozen artifacts and exact derived images support replay after deleting
the authoring project and source cache.

The completed staged acceptance and source/image/test receipts are recorded in
[developer qualification](EXTENSION_DEVELOPER_QUALIFICATION.md).

Runtime requirements and execution placement are separate. Plugins may return
`ovlab_execution_sdk.RuntimeRequirements` through the public SDK hook; the
experiment selects a policy engine. See the [execution backend guide](EXECUTION_BACKENDS.md)
for Docker, persistent external endpoints, pinned Apptainer SIFs and role limits.

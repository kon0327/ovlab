# Standalone plugin projects

The model and benchmark integrations are being extracted without changing their
logical provider IDs or `plugin://` configuration references. Generic metric
and report modules remain bundled with OVLAB.

## Implementation and acceptance plan

1. Preserve each project's component history in an independent repository.
   Extract OpenVLA support as an explicit Python library, then pin its Git URL
   and full commit in each model manifest. Each repository owns its manifest,
   defaults, examples, implementation, dependency locks and image recipes.
2. Make first-use source acquisition explicit in host build/sync operations.
   Inventory, dry-run planning and frozen workers must never fetch implicitly.
   Selected project acquisition must not require unrelated projects. Shared
   source caches are keyed by URL and commit; edited caches are rejected.
3. Publish the four plugins and support library under `kon0327`. Replace their
   in-tree registrations with immutable Git sources, remove the vendored copies,
   and update development/test tooling to use catalog-selected sources.
4. Review the change again, exercise generic local/Git registration and offline
   behavior, and run regression tests. From a clean GitHub checkout with no
   `external/`, build the production images and run training -> checkpoint ->
   LIBERO evaluation -> metrics -> report. Verify canonical artifacts, record
   exact source/image identities, and remove temporary containers/workspaces.

## Design audit

The source of truth stays `plugins/registry.json`; extraction must not introduce
another registry or model-name branches in the core. The project commit,
upstream model/simulator commit and checkpoint/dataset revisions are independent
identities. Support is a library rather than a fifth registered plugin. Its
Python package version describes the SDK-facing API; its declared source commit
identifies exact implementation bytes used by builds and frozen controls.

Plugin Dockerfiles consume OVLAB's generic staged build context. Independence
means no undeclared sibling checkout, host installation or runtime network
access; it does not mean building without the OVLAB SDKs. Local projects remain
supported through an explicit registry override. User configuration, weights,
datasets, existing runs and mutable `external/` development checkouts are not
migration inputs.

Publication preserves existing authorship/history and adds no new license grant.
A green plan or mocked Docker call does not establish a working image/runtime;
those gates are tracked separately below.

## Progress

- Branch: `feat/external-plugin-projects`, starting at
  `fcb42566f96359db62775d12fb3d019d2054f0e7`.
- Component histories extracted into temporary independent repositories.
- All five independent repositories published, with component history retained.
- Common first-use build/control acquisition and cache readers implemented.
- Vendored integration sources removed; integration fixtures use private copies
  resolved through the source catalog, with no network in the test runner.
- Final regression: 1,620 passed, four optional cases skipped; dedicated browser
  gate: 11 passed. All ten production images and all provider controls qualified.
- CPU evaluation/metrics/report/recompute passed; the real training/LIBERO GPU
  workflow is waiting for unrelated GPU work. Its inputs are retained below.

## Published source pins

| Project | Repository | Commit |
| --- | --- | --- |
| openvla-support | [ovlab-openvla-support](https://github.com/kon0327/ovlab-openvla-support) | `9031e7827d97fccd1f0181cecd85a48c46b950de` |
| openvla | [ovlab-plugin-openvla](https://github.com/kon0327/ovlab-plugin-openvla) | `1af61a14fdc94b694e92d7c2fa044d5765db8d62` |
| openvla-oft | [ovlab-plugin-openvla-oft](https://github.com/kon0327/ovlab-plugin-openvla-oft) | `279cba17230dcfebc648842fe96ddc746eaacfee` |
| openvla-quic | [ovlab-plugin-openvla-quic](https://github.com/kon0327/ovlab-plugin-openvla-quic) | `599d010d21169488efb3b1057f08f3fb4a6f84c6` |
| libero | [ovlab-plugin-libero](https://github.com/kon0327/ovlab-plugin-libero) | `dc28f8117766e95fd66e0074ec3f9ed6d2de52d9` |

## Second review

A real network-disabled policy-image check exposed a missing boundary: Git
projects baked into an image were being looked up in the host manifest cache.
The runtime projection now provides explicit locations backed by the build's
recorded source identities. Project and support-library selections keep their
Git URL/commit identities; no `.git` directory, installed-package fallback or
network acquisition is needed. A regression fixture removes all original
sources and Git caches, forbids Git calls, and checks both project and shared
controls, including rejection of a mismatched recorded revision.

The initial clean-checkout build at `7609df8` was stopped after this control
check failed, before completing all recipes. It is diagnostic evidence, not a
completed acceptance gate. Qualification resumes from the corrected commit.

## Regression and CPU qualification

- Full regression: 1,599 passed and four optional cases skipped in the restricted
  environment. Local socket restrictions caused the RPC/HTTP failures; rerunning
  the affected suites with socket access, together with all acquisition,
  configuration, packaging and embedded-source checks, passed **241 tests**.
- Standalone project packaging: **6 passed**. Workflow editor: **21 passed**.
- Dedicated Chromium report suite: **11 passed, zero skipped**.
- Clean GitHub checkout CPU example: independently built policy/benchmark
  services, evaluation, metric execution, report, canonical verification,
  isolated export and independent recomputation all passed. All **58 canonical
  files** remained unchanged; checkout stayed clean and had no root `external/`.
- Production image and real QuIC/LIBERO workflow qualification are in progress.

Qualification receipts and logs are retained outside the checkout under
`/tmp/ovlab-plugin-extraction-20261201/`. User data and development sources are
not qualification workspaces.

The second clean build completed all **10 images** at `058ad2a` in 1,445.6 s,
with a clean checkout and no root `external/`. The isolated control gate then
exposed a further image-scope bug: the shared build registry marked sources for
all ten recipes as installed in every image. Checkpoint-catalog validation in
QuIC selected a different model's validator from that inventory. Build records
now identify only each recipe's own source closure; checkpoint dispatch honors
that installed closure. No concrete model names were added to core dispatch.

The corrected QuIC control path passed a diagnostic read-only overlay check;
this is recorded separately from clean image acceptance. Focused source/build/
training-discovery tests passed **48 cases**. Final cleanup also removed ambient
plugin-directory scanning and framework-version coupling to independently
released plugin recipes; its **180 tests** passed.

The scoped diagnostic gate then passed on **all nine plugin images**, including
all declared policy, benchmark and dataset SDK providers, with networking and
GPU disabled. Checkpoint/source/configuration regression passed **201 tests**.
The final acceptance build repeats the standard recipes from another empty
GitHub checkout with the scope fix embedded; diagnostic mounts are not used in
that gate.

## Final qualification at `beaaed4`

The standard `bash deploy/scripts/build-images.sh` completed all **10 production
images** from a new GitHub checkout at
`beaaed4f436124b67239ab9cf9f2977ca9e2a19c` in **1,502.9 s**. The checkout began
without a project cache or root `external/`, remained clean, and still had no
root `external/` after builds and controls. Source-content SHA-256:
`371c2e2c3b41c6b765b2cbf9d66285d154df3155bc4d31a221658a72be0482d3`.
Every image has clean Git source provenance. Every plugin image passed both its
public offline CLI check and direct loading of **all declared SDK providers**,
with networking disabled, no GPU and no host source mounts. Baked registration
identities match each recipe's own source closure.

The final complete regression passed **1,620 tests**, with four optional cases
skipped, in 1,310.70 s. Dedicated Chromium tests passed **11/11** without skips;
workflow-editor tests passed **21/21**. No concrete model/LIBERO implementation
imports or sibling support paths remain in core packages, applications or
shared deployment scripts.

| Role | Qualified image ID |
| --- | --- |
| `@infrastructure/reporting` | `sha256:3c3ee541b6f12449fc937650210492ea7c580f7396f39795bddf556198b928a2` |
| `openvla/policy-openvla` | `sha256:93bfa08f6a238ac4296d397c075b9569e1d4382842c2a4b87120f26ff4dcfdfb` |
| `openvla/training-openvla` | `sha256:699dbbe8c52f7346792990497c738a0d8b050ffe3d981a62512a7f9edd4b6407` |
| `openvla/finalizer-openvla` | `sha256:905fbd99b707b59ead59df67ad4b15e43b8c1383137b8103a2ef6af0d4917f6c` |
| `openvla-oft/policy-openvla-oft` | `sha256:06d40cd109e014ac376257d2b47c2ed38f67e020777f3222820450c0c330b916` |
| `openvla-quic/policy-openvla-quic` | `sha256:f33ef9407013796634025b79176fa26488fbc3a804b680facabadd69381b9b6b` |
| `openvla-quic/training-openvla-quic` | `sha256:16663a6f7e579e6aeb28da0e5421f153d5b68d7d08632da78c4e3220660348fc` |
| `openvla-quic/finalizer-openvla-quic` | `sha256:c81361b0a59d15ce72a4b0153cb625d3ea06f31e81f41e38912a7d87fc620b1e` |
| `libero/benchmark` | `sha256:78cb5c0f8a3fd2a12cd9b00aa51427afe5d0d06cae19f0936ff53e933966b4b8` |
| `libero/dataset` | `sha256:fc8626feeac4f09db60b38f0f940d609c205575358b181310934860ed0e3b24f` |

### Remaining gate: real QuIC training and LIBERO evaluation

The GPU workflow has **not started**. Its resource guard found another training
process, `quic_wc.pilot.recover train` (PID 3360471), occupying almost all 24 GiB
and 100% GPU compute. That process is outside this qualification and was left
running. Image/SDK checks and CPU evaluation/report qualification do not establish
that this final GPU workflow has passed.

The exact workflow, local profile, Compose environment and isolated dataset
copy are ready under `qualification-final/`. The new Git LIBERO provider reused
the existing immutable dataset identity `dataset-49cb996a15354c54e8e10324ee3ee40f`
and verified all **68 copied files**. Copies share no inodes with the original
store. Original datasets and checkpoint cache were not modified.

After the GPU is free, resume the prepared gate with:

```bash
python /tmp/ovlab-plugin-extraction-20261201/gpu_smoke.py
```

It runs three optimizer steps, finalizes a checkpoint, evaluates it in native
LIBERO, and verifies training/evaluation canonical evidence, checkpoint identity,
workflow integrity, exact metric recomputation, reports and isolated exports.
The script requires at least 21,000 MiB free and never stops another job.

### Cleanup

Nine owned temporary source/build directories and both temporary CPU example
base-image tags were removed. Test-owned `configs/.tests` was removed. Docker
retains only the two pre-existing stopped user containers and their original
RPC volume; no qualification containers or volumes remain. Production images,
exact metric/report execution images, canonical CPU evidence and receipts remain.
The final checkout and independent dataset copy are deliberately retained for
the pending GPU gate. The main worktree is clean after this evidence commit.

# Extension developer qualification — 2026-12-01

The four rollout stages are complete on branch `feat/extension-developer-workflow`,
starting from `7ba919a`. The public [developer guide](EXTENSION_DEVELOPMENT.md)
contains the reusable procedure; this document records acceptance evidence.

## Stages and second reviews

| Stage | Result | Main commits |
| --- | --- | --- |
| Independent local/Git onboarding | CPU images, eval, metric replay and reports passed outside OVLAB's source tree | `84a242c` |
| Standalone CPU CI | Five integrations/support library and the root gate passed hosted CI | `7b12fa1`, `0812840`, `677b016` |
| Compatibility and reviewed source updates | Exact SDK contracts, bounded template dependencies, expected-old-pin validation and rollback passed | `e6ff5f8`, `33a7dea` |
| Optional external metric | Published independent package, local/Git pipeline and replay after deleting authoring sources/registries/caches passed | `4aa7017` and final qualification commit |

Second reviews corrected these concrete issues:

- Idempotent registration now treats omitted/default `extension.json` equally.
- The CPU generator accepts projects outside OVLAB, preserves user edits and
  produces a shell environment aligning host, Compose and replay data roots.
- Hosted root CI explicitly selects the CPU registry; test bootstrap honors that
  selection instead of requiring a developer's production plugin cache.
- All four teaching templates ship their project assets in independently built
  wheels. The gate checks installed resources after deleting build sources.
- The real external-module image build exposed a conflict between packaged
  defaults and the old blanket wheel-data prohibition. The installer now permits
  only the selected module's own `share/ovlab/extensions/PROJECT` resources.
  Foreign paths, scripts, path hooks, base collisions and symlinks remain rejected;
  dependency wheels retain the external-data prohibition.
- Registry registration/update share a stable advisory publication lock and an
  expected-content guard, preserving competing edits. A real concurrent-writer
  test, rollback, invalid API/category/project-ID/config tests passed.
- Paired benchmark configuration examples declare their companion policy fixture
  explicitly in the wheel gate; no implicit example/model dependency is added.

## Published CI commits

All rows passed their hosted CPU workflows. These CI/documentation commits do
not automatically promote the previously GPU-qualified production source pins.

| Project | Published commit |
| --- | --- |
| [openvla](https://github.com/kon0327/ovlab-plugin-openvla) | `213d5887ed30770ebd2eb7b26ed7295fd7f3d5a7` |
| [openvla-oft](https://github.com/kon0327/ovlab-plugin-openvla-oft) | `004c9abc2a5916b9193e235af4ba91d5df3c3948` |
| [openvla-quic](https://github.com/kon0327/ovlab-plugin-openvla-quic) | `d6fbda8cb615dbcaf08eb010e104d0f3354520b5` |
| [libero](https://github.com/kon0327/ovlab-plugin-libero) | `dbaad9483d3e6be201e2a9406846563617c1001d` |
| [support](https://github.com/kon0327/ovlab-openvla-support) | `7d525742e115ad5a985401dfd8e50ef5f07d4d3f` |
| [trace-length](https://github.com/kon0327/ovlab-module-trace-length) | `1ef879af9e4a901a9d13fc7a952ffcfc48a2fce8` |

The first five workflows pin the common gate at framework `7b12fa1`; the final
metric workflow pins framework `33a7dea`, which includes the image-resource fix.
The real external-module Docker qualification used clean framework checkout
`4aa701795de9c327df7ccf22f8d59e8105d54528`, starting without `external/` or a plugin
cache and finishing with a clean checkout. The module README identifies that
framework requirement separately from SDK package bounds.

## Real CPU runs through public CLI

| Scenario | Run ID |
| --- | --- |
| Independent projects — local | `cpu-plugin-example_2026-12-01_15-32-49_593ee3b8` |
| Independent projects — Git | `cpu-plugin-example_2026-12-01_15-34-21_640add25` |
| Reviewed Git update | `cpu-plugin-example_2026-12-01_15-45-37_7d85e2ae` |
| External module — local | `external-trace-length-smoke_2026-12-01_15-56-09_6b8b5120` |
| External module — Git bootstrap | `external-trace-length-smoke_2026-12-01_15-57-43_a8a47933` |
| External module — final Git pin | `external-trace-length-smoke_2026-12-01_16-12-06_498b412e` |

All six runs completed evaluation, canonical verification, exact metric
recomputation and report verification. External-module runs also verified
isolated exports and repeated replay/publication with authoring project,
registry and Git cache unavailable. Every module run retained the same **58
canonical files**, byte for byte. The final Git pin was qualified again after
its documentation/CI change rather than silently advancing an earlier receipt.

With multiplier `2.5`, the three episode results were `2.5`, `5.0`, `5.0`
for accepted action counts `1`, `2`, `2`. Generic task aggregation preserved those
means. The standard report exposed `trace.weighted_length` in HTML/data views
without importing the metric implementation. The actual evaluation/recompute
images each recorded ten project resource files under the selected prefix.

## Tests

- Broad CLI/integration regression: **665 passed, 2 skipped**. The skipped tests
  are explicit manual native LIBERO gates, not CPU failures.
- Final targeted review against current code: **61 passed** (registration,
  updates, configured builds, independent wheels, CPU composition and Git/frozen
  SDK workers).
- Artifact/runtime/module-SDK review: **182 passed**, including resource namespace,
  existing-base and symlink rejection.
- Fresh minimal CPU environment: 36 tests passed before the later review cases;
  the expanded hosted root gate also passed. All five standalone projects passed
  installed-wheel control checks without Torch.
- External metric: **12 own numerical/configuration tests passed in hosted CI**.
- Concurrent/update regression: 9 passed; paired wheel gate: 3 passed. These sets
  overlap other gates and are not additive totals.

Native model/simulator code and production source pins remain unchanged by the
CI rollout. Their preceding image/GPU qualification is recorded separately in
[plugin extraction](PLUGIN_EXTRACTION.md); no new GPU run is claimed here.

## Retained receipts and cleanup

Receipts, build logs, source pins, exact image identities and canonical checksums
remain under `/tmp/ovlab-developer-20261201/`, notably:

- `runs.json`, `update-smoke.json`, `published-ci.json`;
- `module-smoke.json`, `module-current-smoke.json`, `qualification-summary.json`;
- `module-numerical-evidence.json`, `module-image-evidence.json`, `after-cleanup.json`;
- `data/` and `module-data/`: durable runs/exports/module artifacts/checkpoint
  metadata. Exact derived execution images are retained for offline replay.

Nineteen owned checkouts/environments/test workspaces and two CPU example image
tags were removed. The rebuilt reporting base at `4aa7017` and exact replay images
remain. Main registered source caches, global weights/datasets and the user's
two preexisting stopped containers/volume were preserved. No smoke containers,
volumes or generated tracked-tree configurations remain.

After deleting all authoring checkouts, current OVLAB CLI again completed
`report recompute`, `report publish`, `report verify` and isolated `export verify`
with an explicitly absent registry. All 58 final-run canonical files remained
unchanged. This last gate checks that cleanup did not break retained replay.

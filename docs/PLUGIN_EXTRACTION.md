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
- Standalone packaging suites: 6 passed. Targeted OVLAB integration/configuration/
  build suite: 182 passed. Full regression and clean-checkout runtime gates remain.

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

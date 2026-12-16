# OVLAB report module SDK

`ovlab_report_sdk.plugin` and the package initializer require only Python's
standard library. A registered report provider exposes a `ReportModule` instance
or class implementing provider API `"1"`:

1. `describe()` returns an immutable `ReportDefinition`: supported canonical
   schemas and training/evaluation categories, named profiles, required/optional
   recorded metric methods and units, assets, config schema and output kinds.
2. `normalize_config(document, path)` validates owned settings and returns finite
   JSON-compatible values. A report may not select or install metric providers.
3. `render(request)` consumes `ReportRequest.runs` and writes only into the
   core-created `request.staging` directory. Return `ReportOutput` containing
   `ReportFile` declarations with normalized relative POSIX paths. Core verifies
   those files, creates checksums and atomically publishes the output.

Providers with optional rendering dependencies may implement
`resolve_render_config(request)`. The publisher calls this runtime hook
before looking up the build, normalizes changed settings and includes the
effective configuration in the build identity. Return the original
`request.config` to keep the default behavior. The hook must leave staging
and canonical storage untouched.

Runtime DTOs are available lazily from `ovlab_report_sdk.runtime`. Immutable
`CanonicalRunView` metadata includes recorded results, not executable metric
objects. `read_bytes(relative_path)` rejects traversal and symlink escape from
the canonical root. `ReportOutput.validate_files(staging)` bounds declared files.
Core must additionally mount canonical inputs read-only and own staging/inventory
checks: Python contracts are not an operating-system sandbox.

Control hooks must not load model/native/plotting implementations or acquire
resources. Renderers may lazily import selected presentation dependencies. They
never import model/benchmark providers or concrete metric implementations, and
never recompute scientific results. Declare accepted method versions and units
explicitly; absent optional results must retain their recorded reasons. Support
training/evaluation categories and export-only output explicitly when provided.
Core owns compatibility checks, execution identity, locking and publication.

Current production canonical view schemas are `ovlab-run/1.0.0` for evaluation
and `ovlab.training-run/v1` for training. Declare the inputs you actually support;
a module's own JSON output schema is a separate contract. New evaluation and
training preflight checks these declarations before their expensive workloads.


`ReportRequest.context` is an immutable finite JSON snapshot, separate from
provider-owned configuration. A context-only request is permitted for workflow
overviews before the first canonical run exists. Empty runs and empty context
are rejected. The core records context in publication identity.

Production CLI jobs use `html`, `isolated`, `grouped`, `overview` and require an
`index.html` entrypoint. Declare supported jobs explicitly; other jobs (for
example `json`) are valid SDK outputs but do not satisfy a browser pipeline's
capability requirements. All returned files must be declared; symbolic/hard links, extra files,
publication-owned manifests/pointers and outputs outside staging are rejected.

Core request context uses `selection.task_id`/`episode_id` for optional canonical
scope selection, and `comparison.name`/`scope` for grouped jobs. A module can
support these selectors or reject them explicitly. Its owned configuration does
not need standard-provider-specific keys. The standard provider accepts both
categories; their statistics and compatibility rules remain project-owned.

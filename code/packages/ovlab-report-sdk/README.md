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

# Independent read-only report example

This directory is a standalone, wheelable report module. It depends only on the
report SDK and the Python standard library. It can display the example metric,
standard metrics or any other recorded metric without importing their Python
implementations.

The `summary` profile emits `summary.json` from the SDK's read-only canonical
run views. It supports evaluation and training categories, preserves each
recorded metric value/status/config/version, and performs no recomputation. It
accepts only JSON output and writes only into the core-provided staging directory.

Register it independently from the metric example:

```bash
./ovlab module register examples/module-extensions/report-example \
  --registry configs/extensions/module-example.json
./ovlab module check example-report \
  --registry configs/extensions/module-example.json
```

The same project can be registered from a Git URL with a full immutable commit
using `module register URL --commit COMMIT --registry PATH`. The default config
is `module://example-report/default.yaml`; a local override may extend it and
change `settings.title` or `settings.indent`. Profiles and output kinds are
declared in `plugin.py`, rendering is in `runtime.py`. Control imports do not
load numerical packages or another extension project.

This is a phase 1 SDK fixture. Core performs canonical integrity verification,
resource/path validation, staging and atomic publication. The example supplies
presentation files and an explicit output inventory; it does not claim that a
rendered file alone is a published, verified OVLAB report.

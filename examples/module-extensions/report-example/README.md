# Independent read-only report example

This directory is a standalone, wheelable report module. It depends only on the
report SDK and the Python standard library. It displays recorded example,
standard or third-party metric results without importing their implementations.
It accepts canonical evaluation views (`ovlab-run/1.0.0`) and training views
(`ovlab.training-run/v1`). These are input contracts, separate from the example's
own `example.metric-summary/v1` output schema.

The `summary` profile preserves metric values, statuses, reasons, configuration
and method versions in `summary.json`. SDK job `json` emits that file alone;
production jobs `html` and `isolated` add an escaped `index.html`. It performs no
recomputation and writes only into the provided staging directory, returning a
complete file inventory. Core owns canonical integrity, bounded staging, cache
identity, atomic publication and verification.

Register it independently from the metric example:

```bash
./ovlab module register examples/module-extensions/report-example \
  --registry configs/extensions/module-example.json
./ovlab module check example-report \
  --registry configs/extensions/module-example.json
```

The same project can be registered from a Git URL with a full immutable commit
using `module register URL --commit COMMIT --registry PATH`. Select
`module://example-report/default.yaml` explicitly, or extend it in an ignored
local report configuration and change `settings.title` or `settings.indent`.
The complete CPU evaluation recipe is in the
[module developer guide](../../../docs/MODULES.md#run-an-independent-module-pipeline).

Use direct `ovlab eval run CONFIG` for this single-run example. It does not
implement workflow overviews or grouped comparisons; those require additional
declared jobs, such as the standard report provider's `overview` and `grouped`.
Task/episode selection filters recorded result rows through SDK
`context.selection`; it neither reads new signals nor computes new values.
Training does not support task/episode selectors. Training telemetry charts,
workflow navigation and statistical comparisons are deliberately outside this
small presentation example.

Profiles, jobs, config schema and input compatibility are declared in
`plugin.py`; rendering is in `runtime.py`. Control imports load no numerical
packages or other extension project. Declare presentation dependencies and
hashed execution locks explicitly when extending the example. Keep the frozen
module artifact and exact composed image for source-absent offline rerendering;
an installed wheel alone does not establish verified source provenance.

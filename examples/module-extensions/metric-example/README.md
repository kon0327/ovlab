# Independent CPU metric example

This directory is a standalone, wheelable module project. Copy it into a local
project or its own Git repository. It imports the public metric SDK and the
neutral metric runtime contracts; it has no dependency on another example,
model or benchmark package.

`example.trace_length` method `1.0.0` multiplies the accepted action count by a
positive configured weight. The declared unit is `weighted_control_step` and
the result records its normalized configuration/hash. Empty traces lack the
required action field and receive the evaluator's explicit unavailable status.

Register a local project into a private registry from the OVLAB checkout:

```bash
./ovlab module register examples/module-extensions/metric-example \
  --registry configs/extensions/module-example.json
./ovlab module check example-metric \
  --registry configs/extensions/module-example.json
```

Once this directory is a complete Git project, registration uses its URL and a
full immutable commit with `module register URL --commit COMMIT --registry PATH`.
No sibling checkout is required. Runtime dependencies are declared in
`pyproject.toml`; SDK/runtime packages must be supplied by the qualified OVLAB
base or an exact composed dependency lock rather than installed at run time.

`plugin.py` exposes the lightweight control contract and config normalization.
`runtime.py` implements `EpisodeMetricPlugin` and creates public `MetricResult`
objects. Adding another metric requires a new module project/provider, not a
core metric-ID branch. Its default config is
`module://example-metric/default.yaml`; user overrides can extend that reference
and change `settings.multiplier` explicitly.

This project is qualified through production CPU evaluation, generic task
aggregation and exact offline replay, with both local and pinned-Git
registration. The runnable recipe is in the
[module developer guide](../../../docs/MODULES.md#run-an-independent-module-pipeline).
The report example displays its recorded results without importing this package.

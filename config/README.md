# OVLAB configuration

This directory contains versioned generic defaults owned by OVLAB. Use an
explicit `ovlab://` reference, for example `ovlab://protocols/default.yaml`.
Model and benchmark defaults belong to registered plugin projects and use
`plugin://` references. Metric defaults belong to metric modules; select the
standard set with `module://metrics-standard/metric-set/default.yaml`. Report
profiles and export presentation belong to report modules, selected separately
with `reporting.config`.

| Directory | Owner and purpose |
| --- | --- |
| `artifacts/` | Artifact storage settings. |
| `benchmarks/` | Model-free mock benchmark for the CPU test scaffold. LIBERO defaults belong to its plugin. |
| `interfaces/` | Shared observation/action contracts. |
| `local/` | A machine-profile example to copy into the local workspace. |
| `policies/` | A model-free mock policy for descriptor validation and the CPU test scaffold. |
| `protocols/` | Evaluation limits, recording and reproducibility settings. |
| `registry/` | Empty resources for model-free runs. |

The model plugin selects its policy, checkpoint catalog and deployment defaults.
An experiment explicitly selects its benchmark, protocol, metric set and artifact
store. Shared protocols, interfaces and artifact settings remain here. LIBERO
owns its benchmark and renderer profiles; `modules/metrics-standard` owns 13
registered methods and the default 11-method selection. A metric set maps aliases
to metric config references with explicit `enabled` and `required` flags. User
extensions can inherit a module config and override its provider-owned settings;
resolution freezes normalized JSON settings and exact method/source identities.

Create local extensions in [`configs/`](../configs/README.md), rather than editing
these defaults. Files in `configs/` and `experiments/` are ignored by Git. Only
the documented examples under [`examples/`](../examples/README.md) belong to the
public verification set.

The small `protocols/smoke.yaml` protocol verifies execution and reporting. Its
two-step episode limit cannot measure task performance. Real experiments should
select or extend `protocols/default.yaml` and set their own limits explicitly.

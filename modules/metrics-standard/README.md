# Standard OVLAB metric module

This independent project implements 13 scientific methods through metric provider
API `"1"`. Its control entrypoints require only the Python standard library and
`ovlab-metric-sdk`; numerical implementations load only when `create_runtime` is
invoked. Core does not discover these methods by importing this package.

Register the project as `metrics-standard` in the common extension registry from
this local directory or an immutable Git commit. Providers are explicit qualified
references, for example `module:metric:metrics-standard/action-variance`.

Use `module://metrics-standard/metric-set/default.yaml` to select the standard
11-method OVLAB set. The two additional providers `episode-length` and
`control-frequency` have separate modular defaults and can be selected explicitly.
Each provider owns `configs/metrics/<provider>.yaml`; user overrides may `extends`
that config and change `settings`. The examples in `configs/examples/` illustrate
one metric override and one metric-set override. No user experiment is installed
or selected automatically.

Settings use their recorded canonical names, including
`minimum_consecutive_run_length`, `maximum_stable_interval` and `action_indices`.
The maintained default set preserves OVLAB's no-op threshold `0.01`, minimum run
length `5` and gripper interval `3`. Those selected values differ from the general
algorithm constructor defaults; always freeze the selected configs for replay.
`task-success-rate` declares a dependency on the explicitly selected
`task.success` episode result at method version `1.0.0`. Missing selection is an
error; no hidden provider is imported to satisfy it.

The mathematical definitions and status/denominator rules are in
[METHODS.md](METHODS.md). Methods retain version `1.0.0`. The task-success
control/runtime descriptor now includes its existing task macro-summary output
scope; this corrects capability metadata without changing success calculations.
Historical canonical artifacts are not rewritten.

For a comparison of two verified runs, import `EpisodeOutcome` and
`compare_paired_success` from `ovlab_metrics_standard.paired_success`. The
function returns a JSON-compatible result with counts, rates, the exact
McNemar p-value, and a stratified bootstrap interval. See the input contract
and statistical definitions in [METHODS.md](METHODS.md#paired-rollout-success).

`locks/runtime.requirements.txt` pins the numerical dependency for qualified
Python 3.10 Linux workers. The common build layer composes this selected package
and lock over the execution-role base, rejects dependency conflicts and freezes
source bytes. The module performs no Git, download or pip operation at runtime.
Model weights, benchmark implementations, reports and presentation assets do not
belong to this project. Config/source identities, execution environment and exact
method versions must accompany new canonical runs for offline replay.

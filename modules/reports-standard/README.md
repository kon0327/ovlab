# Standard OVLAB report module

This independent package presents recorded evaluation and training evidence
through report provider API `"1"`. Its only provider is
`module:report:reports-standard/standard`; its declared profile is `standard`.
Importing the control entrypoint requires only the standard library and
`ovlab-report-sdk`. Numerical and plotting dependencies load only
when the report runtime is requested.

Register this project explicitly through the common extension registry. Nothing
in the package registers, selects or installs a provider at runtime. Select
`module://reports-standard/report/default.yaml`, or the modular evaluation,
training and workflow configurations beside it. The example in
`configs/examples/report.yaml` extends the evaluation configuration and enables
raw recorded provenance. User overrides can live in ignored local config
directories and use the same explicit `module://` parent reference.

The module owns charts, report models, browser pages, parameter
presentation and grouped-comparison rules. It consumes canonical run views and
recorded metric results; it never imports a model, native benchmark or concrete
metric implementation. Optional standard metric contracts identify the method,
scope and unit supported by specialized views. Missing results retain their
status/reason, incompatible methods remain identified, and other recorded
metrics remain available through generic tables. Rendering never selects or
recomputes a missing metric.

The runtime opens canonical inputs through `ovlab_runner.evidence`. Each
`EvaluationEvidence` or `TrainingEvidence` instance belongs to one rendering
operation on read-only storage. The runner verifies the inventory and owns
trace decoding, array checksums, and access to recorded videos. In-progress
HTML reports can explicitly read finalized episodes from a partial evaluation.
Exports require a final manifest and verified integrity.

`normalize_config` accepts these module-owned settings:

| Setting | Purpose |
| --- | --- |
| `task_id` | Select an evaluation task, or `null` for the run. |
| `episode_id` | Select one evaluation episode for an isolated export. |
| `group_name` | Name a grouped export using a portable identifier. |
| `comparison_mode` | Preserve experiment-scoped shared-task comparison or strict standalone compatibility. |
| `figure_backend` | Select `auto` (default), `svg` or `matplotlib` for evaluation exports. |
| `presentation` | Override packaged report sections, chart builders, boolean display options and evaluation key-parameter lookups. |
| `training_key_parameters` | Supply declarative training key-parameter lookups, or retain the packaged defaults. |

Automatic mode uses the compact SVG charts if Matplotlib is absent. Both
backends publish the same numerical tables. The package extra `figures`
provides full PNG/PDF plots. The selected backend participates in the
derived build identity. Training exports and workflow overviews keep their
own rendering paths.

Presentation overrides retain profile `standard`. The module reads its
defaults from `report_assets/profiles/standard.yaml` and renders HTML with
the packaged dashboard CSS and JavaScript. The provider rejects
`presentation.template`, local template paths and executable expressions.
Supply custom key parameters inline. Source allowlists refer to recorded
canonical documents and accept dotted JSON field paths only.

The four declared output kinds are `html`, `isolated`, `grouped` and `overview`.
Core selects the requested job, supplies read-only canonical inputs and creates
staging. The runtime writes relative files into that staging directory and
returns their exact `ReportOutput` inventory. It does not choose final output
roots, publish files, update `latest.json`, own cache reuse or write canonical
data. Core records input/source/config/asset/environment identity, applies
bounds, checks all output files and publishes atomically. Export-only operation
requests the isolated-export capability while omitting the full report job;
the export's own browser index remains one of its export assets.

Workflow overview requests additionally supply a validated runtime context
containing workflow snapshots and child-artifact links/summaries. The initial
overview may have no completed runs. Workflow state is evidence supplied to a
render request, rather than scientific training configuration or a metric
selection.

The original statistical methods and eligibility rules are documented in
[METHODS.md](METHODS.md). Dashboard scripts, styles and declarative defaults
are package assets declared with SHA-256 checksums by the control contract.
Changing an asset or normalized setting must change the derived-output identity;
it must not change scientific identity or policy/training image identity.

`locks/runtime.requirements.txt` retains the qualified Python 3.10 Linux
reporting dependency pins and hashes. The common module builder installs the
selected wheel/dependency closure over a reporting-role base and rejects base
dependency conflicts. Retain the content-addressed module artifact and exact
qualified worker image for rerendering. The runtime performs no Git, pip,
download or source-cache search. Historical output verification belongs to core
and checks recorded manifests/files without importing the current renderer.
